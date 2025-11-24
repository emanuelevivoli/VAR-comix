#!/usr/bin/env python3
"""
Enhanced Training Script with Unified Feature Management
========================================================

This training script now supports the new unified feature management system.
"""

import gc
import os
import math
import shutil
import sys
import time
import warnings
from functools import partial
from typing import Union

import torch
from torch.utils.data import DataLoader

import dist
import torchvision.utils as vutils

from utils import arg_util, misc
from utils.data import build_dataset
from utils.webdataset_pipeline import create_webdataset_pipeline
from utils.standard_tar_loader import collect_tar_files_from_group
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler, InfiniteBatchSampler
from utils.misc import auto_resume
from utils.unified_feature_system import PathManager
from utils.feature_mapper import FeatureMapper, FeatureBatch, move_to_device
from utils.feature_config import FeatureConfig
from utils.padding_manager import PaddingManager

def normalize_pm1_into_01(x):  # normalize x from [-1, 1] to [0, 1] by (x+1)/2
    return x.add(1).div(2)

class SubsetDataset(torch.utils.data.Dataset):
    """A simple wrapper to limit dataset size without slicing."""
    def __init__(self, dataset, limit):
        self.dataset = dataset
        self.limit = min(limit, len(dataset))
    
    def __len__(self):
        return self.limit
    
    def __getitem__(self, idx):
        if idx >= self.limit:
            raise IndexError("Index out of range")
        return self.dataset[idx]

def build_everything(args: arg_util.Args, path_manager: PathManager):
    
    # resume
    auto_resume_info, start_ep, start_it, trainer_state, args_state = auto_resume(args, 'ar-ckpt*.pth')
    # create tensorboard logger
    tb_lg: Union[misc.DistLogger, misc.TensorboardLogger]
    with_tb_lg = dist.is_master()
    if with_tb_lg:
        os.makedirs(args.tb_log_dir_path, exist_ok=True)
        # noinspection PyTypeChecker
        tb_lg = misc.DistLogger(misc.TensorboardLogger(log_dir=args.tb_log_dir_path, filename_suffix=f'__{misc.time_str("%m%d_%H%M")}'), verbose=True)
        tb_lg.flush()

        # log args
        print(f'global bs={args.glb_batch_size}, local bs={args.batch_size}')
        print(f'initial args:\n{str(args)}')
    else:
        # noinspection PyTypeChecker
        tb_lg = misc.DistLogger(None, verbose=False)
    dist.barrier()

    # log args
    print(f'global bs={args.glb_batch_size}, local bs={args.batch_size}')
    print(f'initial args:\n{str(args)}')
    
    # Create feature config from args (replaces UnifiedFeatureManager)
    feature_config = FeatureConfig(args.features_config)
    print(f"[Feature Config] Using new FeatureConfig system")
    print(f"[Feature Config] Requested features: {feature_config.get_requested_features()}")
    
    # Create feature mapper (neural network component)
    feature_mapper = FeatureMapper(feature_config, output_dim=1024)
    # padding_manager = PaddingManager(feature_config)
    
    initial_patch_size = feature_mapper.get_initial_patch_size()
    print(f"initial_patch_size: {initial_patch_size}")
    print(f"patch_nums: {args.patch_nums}")

    assert initial_patch_size is not None, "initial_patch_size is None"
    assert args.patch_nums is not None, "args.patch_nums is None"
    # TODO: check if it is necessary to assert this
    # assert initial_patch_size == args.patch_nums[0], f"initial_patch_size {initial_patch_size} != args.patch_nums[0] {args.patch_nums[0]}"
    
    # build data with webdataset
    if args.local_debug:
        # local debug mode
        ld_train = ld_val = None
        num_classes = None  # No classification for debug mode
        print(f'[local debug mode] Skip building PT data. {dist.get_world_size()=}')

    else:
        assert args.data_load_reso is not None, "args.data_load_reso is None"

        print(f'[build webdataset data] ...\n')
        
        if args.data_type == 'panel':
            # Use new tar-based dataset system            
            # Collect tar files based on args
            if hasattr(args, 'max_tar_files') and args.max_tar_files is not None:
                # Direct tar file selection
                import glob
                tar_pattern = os.path.join(args.data_path, "*.tar")
                all_tar_paths = glob.glob(tar_pattern)
                all_tar_paths.sort()
                if args.max_tar_files > 0:
                    tar_paths = all_tar_paths[:args.max_tar_files]
                else:
                    tar_paths = all_tar_paths
            else:
                # Use chunk-based selection (backward compatibility)
                chunk_ids = args.idxs if hasattr(args, 'idxs') and args.idxs else [0]
                group_path = os.path.join(args.data_path) #TODO fix this: ,f"group_{chunk_ids[0]:02d}_sort")
                tar_paths = collect_tar_files_from_group(group_path, max_tar_files=getattr(args, 'limit', None))
            
            print(f"[New Dataset] Using {len(tar_paths)} tar files")
            
            # Create transforms
            from torchvision import transforms
            from utils.data import normalize_01_into_pm1
            
            transform = transforms.Compose([
                transforms.Resize((args.data_load_reso, args.data_load_reso)),
                transforms.ToTensor(),
                normalize_01_into_pm1,
            ])
            
            # Check for train/val subdirectories
            train_dir = os.path.join(args.data_path, 'train')
            val_dir = os.path.join(args.data_path, 'val')
            test_dir = os.path.join(args.data_path, 'test')
            
            if os.path.exists(train_dir) and (os.path.exists(val_dir) or os.path.exists(test_dir)):
                print(f"[Dataset] Found train/val directories in {args.data_path}")
                import glob
                train_tar_paths = sorted(glob.glob(os.path.join(train_dir, "*.tar")))
                if os.path.exists(val_dir):
                    val_tar_paths = sorted(glob.glob(os.path.join(val_dir, "*.tar")))
                else:
                    val_tar_paths = sorted(glob.glob(os.path.join(test_dir, "*.tar")))
            else:
                print(f"[Dataset] No train/val directories found, using random split (80/20)")
                # Create random shuffle and then train/val split (80/20)
                import random
                random.shuffle(tar_paths)
                train_tar_paths = tar_paths[:int(0.8 * len(tar_paths))]
                val_tar_paths = tar_paths[int(0.8 * len(tar_paths)):]
            
            # Create datasets (we'll create the actual dataloaders later)
            dataset_train = {'tar_paths': train_tar_paths, 'feature_config': feature_config, 'transform': transform}
            dataset_val = {'tar_paths': val_tar_paths, 'feature_config': feature_config, 'transform': transform}
            
            def count_panels(args, train_tar_paths, val_tar_paths):
                """Count panels from _info.csv file"""
                from utils.file_processors import count_panels_for_training
                
                # Get your feature requirements from FeatureConfig
                required_features = []
                for k, v in feature_config.feature_specs.items():
                    feat_string = v.get_tar_filename_pattern().replace('_', '.').replace('.', '_')
                    required_features.append(f'has{feat_string}')
                
                train_panels, val_panels = count_panels_for_training(
                    data_path=args.data_path,
                    train_tar_paths=train_tar_paths,
                    val_tar_paths=val_tar_paths,
                    filter_classes=['story', 'first-page'],  # Match webdataset_pipeline.py
                    required_features=required_features if required_features else None
                )
                
                return train_panels, val_panels

            train_size, val_size = count_panels(args, train_tar_paths, val_tar_paths)
            num_classes = None  # Not applicable for self-supervised learning

            train_size = 28000 if train_size is None else train_size
            val_size = 7000 if val_size is None else val_size

        else:
            # For non-panel datasets, keep using the old system for now
            num_classes, dataset_train, dataset_val = build_dataset(
                args.data_path,
                args.data_load_reso,
            )
            train_size = len(dataset_train)
            val_size = len(dataset_val)
        
        print(f"[Dataset] Created train: {train_size}, val: {val_size}")
        
        # Create dataloaders
        if args.data_type == 'panel':
            # Use new tar-based dataloaders
            ld_train = create_webdataset_pipeline(
                tar_paths=dataset_train['tar_paths'],
                feature_config=dataset_train['feature_config'],
                batch_size=args.batch_size,
                shuffle_buffer_size=getattr(args, 'shuffle_buffer_size', 100),
                num_workers=args.workers,
                image_transform=dataset_train['transform']
            )
            
            if dataset_val is not None and dataset_val['tar_paths']:
                ld_val = create_webdataset_pipeline(
                    tar_paths=dataset_val['tar_paths'],
                    feature_config=dataset_val['feature_config'],
                    batch_size=max(round(args.batch_size * 1.5), 1),
                    shuffle_buffer_size=getattr(args, 'shuffle_buffer_size', 100),
                    num_workers=args.workers,
                    image_transform=dataset_val['transform']
                )
            else:
                ld_val = None
        else:

            # For non-panel datasets, create traditional dataloaders
            use_dist = getattr(dist, "initialized", lambda: False)() and dist.get_world_size() > 1

            if use_dist:
                batch_sampler = DistInfiniteBatchSampler(
                    dataset_len=train_size,
                    glb_batch_size=args.glb_batch_size,
                    same_seed_for_all_ranks=True,
                    shuffle=True,
                    fill_last=True,
                    rank=dist.get_rank(), world_size=dist.get_world_size(),
                )
            else:
                batch_sampler = InfiniteBatchSampler(
                    dataset_len=train_size,   # ← not "dataset="
                    batch_size=args.batch_size,
                    fill_last=True,
                    shuffle=True,
                    drop_last=False,
                    seed_for_all_rank=0,              # matches your sampler's arg name
                )
            
            # Use default PyTorch collate function for non-panel datasets
            ld_train = DataLoader(
                dataset=dataset_train,
                batch_sampler=batch_sampler,
                num_workers=args.workers,
                pin_memory=True,
                persistent_workers=args.workers > 0,
            )
        
            # create val dataloader
            if dataset_val is not None:
                sampler_val = EvalDistributedSampler(dataset_val, val_size, num_replicas=dist.get_world_size(), rank=dist.get_rank())
                ld_val = DataLoader(dataset_val, batch_size=max(round(args.batch_size * 1.5), 1), sampler=sampler_val, num_workers=args.workers, pin_memory=True, drop_last=False)
            else:
                ld_val = None
        
        print("[Dataloaders] Created successfully")


    # build models
    from torch.nn.parallel import DistributedDataParallel as DDP
    from models import VQVAE, VAR, build_vae_var
    from trainer import VARTrainer
    from utils.amp_sc import AmpOptimizer
    from utils.lr_control import filter_params

    print(f'[build VAE and VARmodel] ...\n')

    device = 'cuda:0' # dist.get_device()
    vae_local: VQVAE
    var_wo_ddp: VAR

    total_tokens = sum(pn ** 2 for pn in args.patch_nums)
    init_pt = torch.randn(1, total_tokens, 768)  # [batch, seq_len, hidden_dim] 

    vae_local, var_wo_ddp = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,        # hard-coded VQVAE hyperparameters
        device=device, patch_nums=args.patch_nums,
        num_classes=num_classes, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini,
        approach=args.approach,
        feature_mapper=feature_mapper,  # Pass the new feature mapper instead
        # padding_manager=padding_manager
    )
    
    vae_ckpt = args.vae_ckpt
    if vae_ckpt is None:
        vae_ckpt = os.path.join(args.data_path, 'vae_ch160v4_withdepth.pth')
    
    # Load VAE checkpoint weights
    print(f'[INIT] Loading VAE checkpoint from: {vae_ckpt}')
    vae_local.load_state_dict(torch.load(vae_ckpt, map_location='cpu'), strict=True)
    print(f'[INIT] VAE checkpoint loaded successfully')

    vae_local: VQVAE = args.compile_model(vae_local, args.vfast)
    var_wo_ddp: VAR = args.compile_model(var_wo_ddp, args.tfast)
    var: DDP = (DDP if dist.initialized() else NullDDP)(var_wo_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=False, broadcast_buffers=False)

    print(f'[INIT] VAR model = {var_wo_ddp}\n\n')
    count_p = lambda m: f'{sum(p.numel() for p in m.parameters())/1e6:.2f}'
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAE', vae_local), ('VAE.enc', vae_local.encoder), ('VAE.dec', vae_local.decoder), ('VAE.quant', vae_local.quantize))]))
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAR', var_wo_ddp),)]) + '\n\n')

    # build optimizer
    names, paras, para_groups = filter_params(var_wo_ddp, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta',
        'ada_gss', 'moe_bias',
        'scale_mul',
    })
    opt_clz = {
        'adam':  partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
    }[args.opt.lower().strip()]
    opt_kw = dict(lr=args.tlr, weight_decay=0)
    print(f'[INIT] optim={opt_clz}, opt_kw={opt_kw}\n')
    
    var_optim = AmpOptimizer(
        mixed_precision=args.fp16, optimizer=opt_clz(params=para_groups, **opt_kw), names=names, paras=paras,
        grad_clip=args.tclip, n_gradient_accumulation=args.ac
    )
    del names, paras, para_groups

    # build trainer
    print(f'[build trainer] ...\n')
    trainer = VARTrainer(
        device=args.device, patch_nums=args.patch_nums, resos=args.resos,
        vae_local=vae_local, var_wo_ddp=var_wo_ddp, var=var,
        var_opt=var_optim, label_smooth=args.ls,
    )
    if trainer_state is not None and len(trainer_state):
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True) # don't load vae again
    del vae_local, var_wo_ddp, var, var_optim
    
    if args.local_debug:
        rng = torch.Generator('cpu')
        rng.manual_seed(0)
        B = 4
        inp = torch.rand(B, 3, args.data_load_reso, args.data_load_reso)
        label = torch.ones(B, dtype=torch.long)
        
        me = misc.MetricLogger(delimiter='  ')
        trainer.train_step(
            it=0, g_it=0, stepping=True, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=args.pg0, prog_wp_it=20,
        )
        trainer.load_state_dict(trainer.state_dict())
        trainer.train_step(
            it=99, g_it=599, stepping=True, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=-1, prog_wp_it=20,
        )
        print({k: meter.global_avg for k, meter in me.meters.items()})
        
        args.dump_log(); tb_lg.flush(); tb_lg.close()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()
        exit(0)
    
    dist.barrier()
    return (
        tb_lg, trainer, start_ep, start_it,
        train_size, ld_train, ld_val
    )

def main_training():
    path_manager: PathManager = PathManager()
    path_manager.set_paths()
    args: arg_util.Args = arg_util.init_dist_and_get_args(path_manager)
        
    if args.local_debug:
        torch.autograd.set_detect_anomaly(True)
    
    (
        tb_lg, trainer,
        start_ep, start_it,
        train_size, ld_train, ld_val
    ) = build_everything(args, path_manager)    

    # TODO: fix this, manually set
    validate_train = False # args.validate_train
    generate_train_images = False # args.generate_train_images
    generate_val_images = False # args.generate_val_images

    iters_train = train_size // args.batch_size
        
    # train
    start_time = time.time()
    best_L_mean, best_L_tail, best_acc_mean, best_acc_tail = 999., 999., -1., -1.
    best_val_loss_mean, best_val_loss_tail, best_val_acc_mean, best_val_acc_tail = 999, 999, -1, -1

    print(f'[start time]: {start_time}')
    
    L_mean, L_tail = -1, -1
    for ep in range(start_ep, args.ep):
        if hasattr(ld_train, 'sampler') and hasattr(ld_train.sampler, 'set_epoch'):
            ld_train.sampler.set_epoch(ep)
            if ep < 3:
                # noinspection PyArgumentList
                print(f'[{type(ld_train).__name__}] [ld_train.sampler.set_epoch({ep})]', flush=True, force=True)
        tb_lg.set_step(ep * iters_train)
        
        stats, (sec, remain_time, finish_time) = train_one_ep(
            ep, ep == start_ep, start_it if ep == start_ep else 0, args, tb_lg, ld_train, iters_train, trainer
        )
        
        L_mean, L_tail, acc_mean, acc_tail, grad_norm = stats['Lm'], stats['Lt'], stats['Accm'], stats['Acct'], stats['tnm']
        best_L_mean, best_acc_mean = min(best_L_mean, L_mean), max(best_acc_mean, acc_mean)
        if L_tail != -1: best_L_tail, best_acc_tail = min(best_L_tail, L_tail), max(best_acc_tail, acc_tail)
        args.L_mean, args.L_tail, args.acc_mean, args.acc_tail, args.grad_norm = L_mean, L_tail, acc_mean, acc_tail, grad_norm
        args.cur_ep = f'{ep+1}/{args.ep}'
        args.remain_time, args.finish_time = remain_time, finish_time
        
        AR_ep_loss = dict(L_mean=L_mean, L_tail=L_tail, acc_mean=acc_mean, acc_tail=acc_tail)
        if validate_train:
            AR_ep_train_loss = dict(L_mean=L_mean, L_tail=L_tail, acc_mean=acc_mean, acc_tail=acc_tail)
        is_val_and_also_saving = (ep + 1) % args.val_every == 0 or (ep + 1) == args.ep
        if is_val_and_also_saving:

            if validate_train:
                # train
                train_loss_mean, train_loss_tail, train_acc_mean, train_acc_tail, _, _ = trainer.eval_one_ep(ld_train)
                AR_ep_train_loss.update(vL_mean=train_loss_mean, vL_tail=train_loss_tail, vacc_mean=train_acc_mean, vacc_tail=train_acc_tail)
            
            # Only generate images every few validations for speed:
            if generate_train_images and ((ep + 1) % max(args.val_every * 3, 10) == 0 or (ep + 1) == args.ep):
                train_img_source, train_img_recon, _ = trainer.image_ep(ld_train)
            else:
                train_img_source, train_img_recon = None, None

            # Only generate images every few validations for speed
            if generate_val_images and ((ep + 1) % max(args.val_every * 3, 10) == 0 or (ep + 1) == args.ep):
                val_img_source, val_img_recon, _ = trainer.image_ep(ld_val)
            else:
                val_img_source, val_img_recon = None, None

            # validation
            val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail, tot, cost = trainer.eval_ep(ld_val)
            best_updated = best_val_loss_tail > val_loss_tail
            best_val_loss_mean, best_val_loss_tail = min(best_val_loss_mean, val_loss_mean), min(best_val_loss_tail, val_loss_tail)
            best_val_acc_mean, best_val_acc_tail = max(best_val_acc_mean, val_acc_mean), max(best_val_acc_tail, val_acc_tail)
            AR_ep_loss.update(vL_mean=val_loss_mean, vL_tail=val_loss_tail, vacc_mean=val_acc_mean, vacc_tail=val_acc_tail)
            args.vL_mean, args.vL_tail, args.vacc_mean, args.vacc_tail = val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail
            print(f' [*] [ep{ep}]  (val {tot})  Lm: {L_mean:.4f}, Lt: {L_tail:.4f}, Acc m&t: {acc_mean:.2f} {acc_tail:.2f},  Val cost: {cost:.2f}s')
            # images
            if dist.is_master():  # Changed from is_local_master() to is_master()
                local_out_ckpt = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
                local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')
                print(f'[saving ckpt] ...', end='', flush=True)
                torch.save({
                    'epoch':    ep+1,
                    'iter':     0,
                    'trainer':  trainer.state_dict(),
                    'args':     args.state_dict(),
                }, local_out_ckpt)
                if best_updated:
                    shutil.copy(local_out_ckpt, local_out_ckpt_best)
                print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt}', flush=True, clean=True)
                
                # save images to tensorboard
                if train_img_source is not None:
                    for i, (inp, gen_img) in enumerate(zip(train_img_source, train_img_recon)):
                        grid = vutils.make_grid([normalize_pm1_into_01(inp), normalize_pm1_into_01(gen_img)], normalize=True, scale_each=True)
                        tb_lg.log_image(f'train/ep{ep}_id{i}', grid, ep)
                if val_img_source is not None and val_img_recon is not None:
                    for i, (inp, gen_img) in enumerate(zip(val_img_source, val_img_recon)):
                        grid = vutils.make_grid([normalize_pm1_into_01(inp), normalize_pm1_into_01(gen_img)], normalize=True, scale_each=True)
                        tb_lg.log_image(f'val/ep{ep}_id{i}', grid, ep)
            dist.barrier()
        
        print(    f'     [ep{ep}]  (training )  Lm: {best_L_mean:.3f} ({L_mean:.3f}), Lt: {best_L_tail:.3f} ({L_tail:.3f}),  Acc m&t: {best_acc_mean:.2f} {best_acc_tail:.2f},  Remain: {remain_time},  Finish: {finish_time}', flush=True)
        tb_lg.update(head='AR_ep_loss', step=ep+1, **AR_ep_loss)
        if validate_train:
            tb_lg.update(head='AR_ep_train_loss', step=ep+1, **AR_ep_train_loss)
        tb_lg.update(head='AR_z_burnout', step=ep+1, rest_hours=round(sec / 60 / 60, 2))
        args.dump_log(); tb_lg.flush()
    
    total_time = f'{(time.time() - start_time) / 60 / 60:.1f}h'
    print('\n\n')
    print(f'  [*] [PT finished]  Total cost: {total_time},   Lm: {best_L_mean:.3f} ({L_mean}),   Lt: {best_L_tail:.3f} ({L_tail})')
    print('\n\n')
    
    del stats
    del iters_train, ld_train
    time.sleep(3), gc.collect(), torch.cuda.empty_cache(), time.sleep(3)
    
    args.remain_time, args.finish_time = '-', time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 60))
    print(f'final args:\n\n{str(args)}')
    args.dump_log(); tb_lg.flush(); tb_lg.close()
    dist.barrier()


def train_one_ep(ep: int, is_first_ep: bool, start_it: int, args: arg_util.Args, tb_lg: misc.TensorboardLogger, ld_or_itrt, iters_train: int, trainer):
    # import heavy packages after Dataloader object creation
    from trainer import VARTrainer
    from utils.lr_control import lr_wd_annealing
    trainer: VARTrainer
    
    step_cnt = 0
    me = misc.MetricLogger(delimiter='  ')
    me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
    me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})')) for x in ['Lm', 'Lt']]
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})')) for x in ['Accm', 'Acct']]
    header = f'[Ep]: [{ep:4d}/{args.ep}]'
    
    if is_first_ep:
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        warnings.filterwarnings('ignore', category=UserWarning)
    g_it, max_it = ep * iters_train, args.ep * iters_train
    
    print(f"[DEBUG] Starting epoch {ep} loop...")
    loop_start = time.time()
    
    for it, (inp, features, masks) in me.log_every(start_it, iters_train, ld_or_itrt, 30 if iters_train > 8000 else 5, header):
        data_load_time = time.time() - loop_start
        # print(f"[DEBUG] Data loaded for it={it}. Time taken: {data_load_time:.2f}s")
        
        g_it = ep * iters_train + it
        if it < start_it: continue
        if is_first_ep and it == start_it: warnings.resetwarnings()
        
        inp = inp.to(args.device, non_blocking=True)
        # Create FeatureBatch from the new format
        # label is input features from text/vision/both modalities
        label = FeatureBatch((features, masks)).to(args.device)

        args.cur_it = f'{it+1}/{iters_train}'
        
        wp_it = args.wp * iters_train
        min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(args.sche, trainer.var_opt.optimizer, args.tlr, args.twd, args.twde, g_it, wp_it, max_it, wp0=args.wp0, wpe=args.wpe)
        args.cur_lr, args.cur_wd = max_tlr, max_twd
        
        if args.pg: # default: args.pg == 0.0, means no progressive training, won't get into this
            if g_it <= wp_it: prog_si = args.pg0
            elif g_it >= max_it*args.pg: prog_si = len(args.patch_nums) - 1
            else:
                delta = len(args.patch_nums) - 1 - args.pg0
                progress = min(max((g_it - wp_it) / (max_it*args.pg - wp_it), 0), 1) # from 0 to 1
                prog_si = args.pg0 + round(progress * delta)    # from args.pg0 to len(args.patch_nums)-1
        else:
            prog_si = -1
        
        stepping = (g_it + 1) % args.ac == 0
        step_cnt += int(stepping)

        # print(label)
        
        grad_norm, scale_log2 = trainer.train_step(
            it=it, g_it=g_it, stepping=stepping, metric_lg=me, tb_lg=tb_lg,
            inp_B3HW=inp, label_B=label, prog_si=prog_si, prog_wp_it=args.pgwp * iters_train,
        )
        
        me.update(tlr=max_tlr)
        tb_lg.set_step(step=g_it)
        tb_lg.update(head='AR_opt_lr/lr_min', sche_tlr=min_tlr)
        tb_lg.update(head='AR_opt_lr/lr_max', sche_tlr=max_tlr)
        tb_lg.update(head='AR_opt_wd/wd_max', sche_twd=max_twd)
        tb_lg.update(head='AR_opt_wd/wd_min', sche_twd=min_twd)
        tb_lg.update(head='AR_opt_grad/fp16', scale_log2=scale_log2)
        
        if args.tclip > 0:
            tb_lg.update(head='AR_opt_grad/grad', grad_norm=grad_norm)
            tb_lg.update(head='AR_opt_grad/grad', grad_clip=args.tclip)
    
    try:
        if dist.initialized():
            me.synchronize_between_processes()
    except (ValueError, RuntimeError) as e:
        print(f"Warning: Metric synchronization failed: {e}")
        # Continue without synchronization if it fails
        pass
    
    return {k: meter.global_avg for k, meter in me.meters.items()}, me.iter_time.time_preds(max_it - (g_it + 1) + (args.ep - ep) * 15)


class NullDDP(torch.nn.Module):
    def __init__(self, module, *args, **kwargs):
        super(NullDDP, self).__init__()
        self.module = module
        self.require_backward_grad_sync = False
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


if __name__ == '__main__':
    try: main_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()
