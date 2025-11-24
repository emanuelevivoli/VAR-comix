from typing import Optional, Tuple
import torch
import torch.nn as nn

from .quant import VectorQuantizer2
from .var import VAR
from .vqvae import VQVAE


def build_vae_var(
    # Shared args
    device: torch.device, patch_nums:Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),   # 10 steps by default
    # VQVAE args
    V:int =4096, Cvae:int =32, ch:int =160, share_quant_resi:int =4,
    # VAR args
    num_classes:Optional[int]=1000,
    depth: int=16, 
    shared_aln: bool=False, 
    attn_l2_norm: bool=True,
    # ---
    flash_if_available: bool=True,
    fused_if_available: bool=True,
    init_adaln: float=0.5,
    init_adaln_gamma: float=1e-5,
    init_head: float=0.02,
    init_std: float=-1,    # init_std < 0: automated
    # VARHF args
    approach: Optional[str] = None,
    feature_mapper=None,   # New parameter for FeatureMapper
    # padding_manager=None,
) -> Tuple[VQVAE, VAR]:
    # VAR args
    heads: int = depth
    width: int = depth * 64
    dpr: float = 0.1 * depth/24
    
    # disable built-in initialization for speed
    for clz in (nn.Linear, nn.LayerNorm, nn.BatchNorm2d, nn.SyncBatchNorm, nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d):
        setattr(clz, 'reset_parameters', lambda self: None)
    
    # build models
    vae_local = VQVAE(vocab_size=V, z_channels=Cvae, ch=ch, test_mode=True, share_quant_resi=share_quant_resi, v_patch_nums=patch_nums).to(device)
    var_wo_ddp = VAR(
        vae_local=vae_local,
        num_classes=num_classes, depth=depth, embed_dim=width, num_heads=heads, drop_rate=0., attn_drop_rate=0., drop_path_rate=dpr,
        norm_eps=1e-6, shared_aln=shared_aln, cond_drop_rate=0.1,
        attn_l2_norm=attn_l2_norm,
        patch_nums=patch_nums,
        flash_if_available=flash_if_available, fused_if_available=fused_if_available,
        approach=approach, feature_mapper=feature_mapper
        # padding_manager=padding_manager
    ).to(device)
    var_wo_ddp.init_weights(init_adaln=init_adaln, init_adaln_gamma=init_adaln_gamma, init_head=init_head, init_std=init_std)
    
    return vae_local, var_wo_ddp
