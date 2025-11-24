import math
from functools import partial
from typing import Optional, Tuple, Union, Dict

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

import dist
from models.basic_var import AdaLNBeforeHead, AdaLNSelfAttn
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from models.vqvae import VQVAE, VectorQuantizer2
from utils.feature_mapper import FeatureBatch
from utils.padding_manager import PaddingManager

class SharedAdaLin(nn.Linear):
    def forward(self, cond_BD):
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).view(-1, 1, 6, C)   # B16C


class VAR(nn.Module):
    def __init__(
        self, vae_local: VQVAE,
        num_classes:Optional[int]=1000, depth:int=16, embed_dim:int=1024,
        approach=None, feature_mapper=None,  # Added feature_mapper
        #  padding_manager=None,
        num_heads=16, mlp_ratio=4., drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
        norm_eps=1e-6, shared_aln=False, cond_drop_rate=0.1,
        attn_l2_norm=False,
        patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),   # 10 steps by default
        flash_if_available=True, fused_if_available=True,
    ):
        super().__init__()
                    
        # 0. hyperparameters
        assert embed_dim % num_heads == 0
        self.Cvae, self.V = vae_local.Cvae, vae_local.vocab_size
        self.depth, self.C, self.D, self.num_heads = depth, embed_dim, embed_dim, num_heads
        
        self.cond_drop_rate = cond_drop_rate
        self.prog_si = -1   # progressive training
        
        # Get feature configuration and initial tokens
        self.approach = approach
        self.feature_mapper = feature_mapper    # New feature mapper
        # self.padding_manager = padding_manager
        
        # Use new feature mapper if available, otherwise fall back to old system
        if self.feature_mapper is not None:
            # Use new FeatureMapper system
            raw_initial_tokens = self.feature_mapper.get_total_tokens_with_bos()
            
            # Initialize padding manager
            # We need feature_config for PaddingManager, but it's inside feature_mapper
            self.padding_manager = PaddingManager(self.feature_mapper.feature_config)
            
            # TODO: removed this caused it is wrong.
            # Calculate square size for 2D attention ensuring sqrt is multiple of 4
            # This guarantees total sequence length (input + VQVAE tokens) is divisible by 8
            # current_sqrt = math.ceil(math.sqrt(raw_initial_tokens))
            # input_sqrt_size = ((current_sqrt + 3) // 4) * 4
            # if input_sqrt_size < current_sqrt: input_sqrt_size += 4
            
            import math
            input_sqrt_size = math.ceil(math.sqrt(raw_initial_tokens))
            padded_input_size = input_sqrt_size ** 2
            
            self.initial_tokens = padded_input_size
            self.input_sqrt_size = input_sqrt_size
            
            print(f"[VAR] New FeatureMapper: Raw tokens={raw_initial_tokens}, Padded to square: {padded_input_size} (sqrt={input_sqrt_size})")
            
        else:
            # For class embeddings, use standard setup with 1 initial token
            self.initial_tokens = 1
            self.input_sqrt_size = 1
            print(f"[VAR] Class embedding mode: 1 token")
        
        # Keep original patch_nums for image generation
        self.patch_nums: Tuple[int] = patch_nums
        self.patch_nums_w_input = tuple([self.input_sqrt_size] + list(self.patch_nums[1:]))
        
        # Calculate sequence lengths including initial tokens
        self.L = sum(pn ** 2 for pn in self.patch_nums_w_input)
        self.first_l = self.patch_nums_w_input[0] ** 2
        
        # self.L = self.initial_tokens + sum(pn ** 2 for pn in self.patch_nums)
        # self.first_l = self.initial_tokens
        print(f"self.first_l: {self.first_l}")
        print(f"self.patch_nums: {self.patch_nums}")
        print(f"self.patch_nums_w_input: {self.patch_nums_w_input}")

        #TODO: check if begin_ends consider only generated patch or also initial tokens
        self.begin_ends = []
        # self.begin_ends.append((0, self.initial_tokens))
        # cur = self.initial_tokens  # originally 0
        cur = 0
        for pn in self.patch_nums_w_input:
            self.begin_ends.append((cur, cur+pn ** 2))
            cur += pn ** 2
        
        self.num_stages_minus_1 = len(self.patch_nums_w_input) - 1
        # self.num_stages_minus_1 = len(self.patch_nums) # - 1
        self.rng = torch.Generator(device=dist.get_device())
        
        # 1. input (word) embedding
        quant: VectorQuantizer2 = vae_local.quantize
        self.vae_proxy: Tuple[VQVAE] = (vae_local,)
        self.vae_quant_proxy: Tuple[VectorQuantizer2] = (quant,)
        self.word_embed = nn.Linear(self.Cvae, self.C)
        
        # 2. class embedding
        init_std = math.sqrt(1 / self.C / 3)
        if self.feature_mapper is not None:
            # Use new FeatureMapper system
            self.approach = 'concept'
            # feature_mapper is already created and passed in, just initialize weights
            self.feature_mapper.init_weights(init_std)
            print(f"[VAR] Using new FeatureMapper with {self.feature_mapper.get_total_tokens_with_bos()} tokens")
                
        else:  # Class embedding case
            print('class embedding, no text or vision embedding')
            self.approach = 'class'
            self.num_classes: int = 1000 if num_classes is None else num_classes
            self.uniform_prob = torch.full((1, self.num_classes), 
                fill_value=1.0 / self.num_classes, dtype=torch.float32, device=dist.get_device())
            self.class_emb = nn.Embedding(self.num_classes + 1, self.C)
            nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)

        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)
        
        # 3. absolute position embedding TODO: implement a different pos-token for each Feature type.
        pos_1LC = []
        # add initial tokens
        # pe = torch.empty(1, self.initial_tokens, self.C)
        # nn.init.trunc_normal_(pe, mean=0, std=init_std)
        # pos_1LC.append(pe)
        # add patch tokens
        for i, pn in enumerate(self.patch_nums_w_input):
            pe = torch.empty(1, pn*pn, self.C)
            nn.init.trunc_normal_(pe, mean=0, std=init_std)
            pos_1LC.append(pe)
        pos_1LC = torch.cat(pos_1LC, dim=1)     # 1, L, C
        assert tuple(pos_1LC.shape) == (1, self.L, self.C), f"pos_1LC.shape: {tuple(pos_1LC.shape)} != (1, {self.L}, {self.C})"
        self.pos_1LC = nn.Parameter(pos_1LC)
        # level embedding (similar to GPT's segment embedding, used to distinguish different levels of token pyramid)
        self.lvl_embed = nn.Embedding(len(self.patch_nums_w_input), self.C)
        # self.lvl_embed = nn.Embedding(len(self.patch_nums)+1, self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=init_std)
        
        # 4. backbone blocks
        self.shared_ada_lin = nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6*self.C)) if shared_aln else nn.Identity()
        # if shared_aln:
        #     self.shared_ada_lin = SharedAdaLin(self.D, 6 * self.C)
        # else:
        #     self.shared_ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(self.D, 6 * self.C))
        
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        self.drop_path_rate = drop_path_rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule (linearly increasing)
        self.blocks = nn.ModuleList([
            AdaLNSelfAttn(
                cond_dim=self.D, shared_aln=shared_aln,
                block_idx=block_idx, embed_dim=self.C, norm_layer=norm_layer, num_heads=num_heads, mlp_ratio=mlp_ratio,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[block_idx], last_drop_p=0 if block_idx == 0 else dpr[block_idx-1],
                attn_l2_norm=attn_l2_norm,
                flash_if_available=flash_if_available, fused_if_available=fused_if_available,
            )
            for block_idx in range(depth)
        ])
        
        fused_add_norm_fns = [b.fused_add_norm_fn is not None for b in self.blocks]
        self.using_fused_add_norm_fn = any(fused_add_norm_fns)
        print(
            f'\n[constructor]  ==== flash_if_available={flash_if_available} ({sum(b.attn.using_flash for b in self.blocks)}/{self.depth}), fused_if_available={fused_if_available} (fusing_add_ln={sum(fused_add_norm_fns)}/{self.depth}, fusing_mlp={sum(b.ffn.fused_mlp_func is not None for b in self.blocks)}/{self.depth}) ==== \n'
            f'    [VAR config ] embed_dim={embed_dim}, num_heads={num_heads}, depth={depth}, mlp_ratio={mlp_ratio}\n'
            f'    [drop ratios ] drop_rate={drop_rate}, attn_drop_rate={attn_drop_rate}, drop_path_rate={drop_path_rate:g} ({torch.linspace(0, drop_path_rate, depth)})',
            end='\n\n', flush=True
        )
        
        # 5. attention mask used in training (for masking out the future)
        #    it won't be used in inference, since kv cache is enabled
        # original code: 
        d: torch.Tensor = torch.cat([torch.full((pn*pn,), i) for i, pn in enumerate(self.patch_nums_w_input)]).view(1, self.L, 1)
        # initial_d = torch.full((self.initial_tokens,), -1)  # create mask for initial tokens (they can attend to each other)
        # patch_d = torch.cat([torch.full((pn*pn,), i) for i, pn in enumerate(self.patch_nums)]) # create mask for patch tokens
        # d = torch.cat([initial_d, patch_d]).view(1, self.L, 1)  # Combine them

        # Ensure dimensions match
        assert d.size(1) == self.pos_1LC.size(1), f"Level mask size {d.size(1)} doesn't match position embedding size {self.pos_1LC.size(1)}"

        dT = d.transpose(1, 2)    # dT: 11L
        lvl_1L = dT[:, 0].contiguous()
        self.register_buffer('lvl_1L', lvl_1L)
        
        # Calculate the final padded length (multiple of 8) for FlashAttention
        # This is the maximum possible length, including all VQVAE tokens and padding
        self.padded_L = self.feature_mapper.get_padded_length(self.L)

        print(f"[VAR] Creating attention bias: original L={self.L}, padded L={self.padded_L}")

        # Create attention bias for the original sequence
        attn_bias_original = torch.where(d >= dT, 0., -torch.inf).reshape(1, 1, self.L, self.L)
        # Create the full padded attention bias matrix
        attn_bias_for_masking = torch.full((1, 1, self.padded_L, self.padded_L), float('-inf'), dtype=torch.float32)
        # Copy the original attention pattern to the top-left corner
        attn_bias_for_masking[:, :, :self.L, :self.L] = attn_bias_original 

        self.register_buffer('attn_bias_for_masking', attn_bias_for_masking.contiguous())
        
        # 6. classifier head
        # TODO: head_nm was gone and cond_dim=self.D was passed to head.
        # self.head = AdaLNBeforeHead(self.C, self.V, cond_dim=self.D, shared_aln=shared_aln)
        self.head_nm = AdaLNBeforeHead(self.C, self.D, norm_layer=norm_layer)
        self.head = nn.Linear(self.C, self.V)

        # 7. initialize weights
        # self.apply(self._init_weights)
    
    # def _init_weights(self, m):
    #     if isinstance(m, nn.Linear):
    #         nn.init.trunc_normal_(m.weight, std=0.02)
    #         if isinstance(m, nn.Linear) and m.bias is not None:
    #             nn.init.constant_(m.bias, 0)
    #     elif isinstance(m, nn.LayerNorm):
    #         nn.init.constant_(m.bias, 0)
    #         nn.init.constant_(m.weight, 1.0)
    
    # TODO: this was removed, check if it is still needed
    def get_logits(self, h_or_h_and_residual: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], cond_BD: Optional[torch.Tensor]):
        if not isinstance(h_or_h_and_residual, torch.Tensor):
            h, resi = h_or_h_and_residual   # fused_add_norm must be used
            h = resi + self.blocks[-1].drop_path(h)
        else:                               # fused_add_norm is not used
            h = h_or_h_and_residual
        return self.head(self.head_nm(h.float(), cond_BD).float()).float()
    
    def _get_attn_bias_for_masking(self, padding_mask: torch.Tensor, start: int, end: int, training: bool=True) -> torch.Tensor:
        """
        Create attention bias for masking out padding tokens.
        The bias has vertical and horizontal masking for the first block (padded input embeddings).
        """
        B, seq_len = padding_mask.shape
        
        if training:
            padded_end = min(end, seq_len)  
            attn_bias = self.attn_bias_for_masking[:, :, :padded_end, :padded_end].expand(B, -1, -1, -1)

            # Create a full-sequence mask of shape [B, padded_end]
            full_seq_mask = padding_mask[:, :padded_end].bool()

            # Create a combined mask for both dimensions
            combined_mask = full_seq_mask.unsqueeze(1).unsqueeze(1) & full_seq_mask.unsqueeze(2).unsqueeze(1)

            # Set positions corresponding to padding to -infinity
            attn_bias = attn_bias.masked_fill(~combined_mask, -float('inf'))
            
        else:
            # Inference mode: sequence grows due to KV caching, extend as needed
            padded_end = end  # Use full end, don't cap at original seq_len
            
            # Extract the relevant portion of the attention bias
            attn_bias = self.attn_bias_for_masking[:, :, :padded_end, :padded_end].expand(B, -1, -1, -1)

            # For inference, generated tokens are always valid, so extend the mask
            if end > seq_len:
                extended_mask = torch.ones(B, end, device=padding_mask.device, dtype=padding_mask.dtype)
                extended_mask[:, :seq_len] = padding_mask
                full_seq_mask = extended_mask[:, :padded_end].bool()
            else:
                full_seq_mask = padding_mask[:, :padded_end].bool()
                
            combined_mask = full_seq_mask.unsqueeze(1).unsqueeze(1) & full_seq_mask.unsqueeze(2).unsqueeze(1)
            attn_bias = attn_bias.masked_fill(~combined_mask, -float('inf'))
            
        # Handle autoregressive case
        if start > 0:
            attn_bias = attn_bias[:, :, start:padded_end, :padded_end]
        # Expand to include the number of attention heads
        attn_bias = attn_bias.expand(-1, self.num_heads, -1, -1)
        
        return attn_bias

    @torch.no_grad()
    def autoregressive_infer_cfg(
        self, B: int, label_B: FeatureBatch,
        g_seed: Optional[int] = None, cfg=1.5, top_k=0, top_p=0.0,
        more_smooth=False,
    ) -> torch.Tensor:   # returns reconstructed image (B, 3, H, W) in [0, 1]
        """
        only used for inference, on autoregressive mode
        :param B: batch size
        :param label_B: feature dictionaries for 'concept' approach, int for 'class' approach, or None
        :param g_seed: random seed
        :param cfg: classifier-free guidance ratio
        :param top_k: top-k sampling
        :param top_p: top-p sampling
        :param more_smooth: smoothing the pred using gumbel softmax; only used in visualization, not used in FID/IS benchmarking
        :return: if returns_vemb: list of embedding h_BChw := vae_embed(idx_Bl), else: list of idx_Bl
        """
        # TODO: support FlashAttention padding (multiple of 8) at EVERY step
        # TODO: use the new per-feature mapper
        
        # Save original RNG state if g_seed is provided
        if g_seed is not None:
            orig_state = self.rng.get_state()   # Save the current state
            self.rng.manual_seed(g_seed)
            rng = self.rng
        else:
            rng = None
        
        if self.approach == 'concept':
            # Expected input: label_B is a dict with 'text' and 'vision' keys containing nested feature dictionaries
            if not isinstance(label_B, FeatureBatch):
                raise ValueError(f"For 'concept' approach, label_B must be a dict, got {type(label_B)}")
            
            # Convert nested label_B structure to flat format expected by FeatureMapper
            feature_data, padding_masks = label_B.to_feature_mapper_format()
            
            if not feature_data:
                raise ValueError("No feature data provided in label_B")
            
            # Call feature mapper with return_tensors=True to get concatenated output
            token_embeddings, padding_mask = self.feature_mapper(
                feature_data, 
                padding_masks,
                None,  # No masking during inference
                # return_dict=False,
                # return_tensors=True
            )

            # Generate unconditional embeddings
            unconditional_token_embeddings, unconditional_padding_mask = self.feature_mapper.get_unconditional_embeddings(
                B, feature_data, padding_masks, return_dict=False, return_tensors=True
            )
            
            # Stage 1: concat unconditional embeddings
            token_embeddings = torch.cat([token_embeddings, unconditional_token_embeddings], dim=0)
            padding_mask = torch.cat([padding_mask, unconditional_padding_mask], dim=0)
            
            # Stage 2: Pad inputs to perfect square with BOS placement logic
            # Use new method that ensures sqrt is multiple of 4
            token_embeddings, padding_mask, sqrt_size = self.padding_manager.pad_input_to_sqrt(token_embeddings, padding_mask, has_bos=True)
            
            # mean pooling over the sequence length, consider the padding tokens
            cond_BD = (token_embeddings * padding_mask.unsqueeze(-1)).sum(dim=1) / padding_mask.sum(dim=1, keepdim=True)
            sos = token_embeddings
            
        elif self.approach == 'class':  # class embedding case
            if label_B is None:
                label_B = torch.multinomial(self.uniform_prob, num_samples=B, replacement=True, generator=rng).reshape(B)
            elif isinstance(label_B, int):
                label_B = torch.full((B,), fill_value=self.num_classes if label_B < 0 else label_B, 
                    device=self.lvl_1L.device)
            
            # Get conditional and unconditional embeddings
            cond_emb = self.class_emb(label_B)
            uncond_emb = self.class_emb(torch.full_like(label_B, fill_value=self.num_classes))
            sos = cond_BD = torch.cat([cond_emb, uncond_emb], dim=0)
            sos = sos.unsqueeze(1)

        else:
            raise NotImplementedError(f'{self.approach} is not implemented')

        # aka: x_BLC
        lvl_pos = self.lvl_embed(self.lvl_1L) + self.pos_1LC
        # aka: sos
        next_token_map = sos.expand(2 * B, self.first_l, -1) + self.pos_start.expand(2 * B, self.first_l, -1) + lvl_pos[:, :self.first_l]
        
        cur_L = 0
        f_hat = sos.new_zeros(B, self.Cvae, self.patch_nums_w_input[-1], self.patch_nums_w_input[-1])
        
        # TODO: remove this
        # for b in self.blocks: b.attn.kv_caching(False)
        for si, pn in enumerate(self.patch_nums_w_input):   # si: i-th segment
            ratio = si / self.num_stages_minus_1
            last_L = cur_L
            cur_L += pn*pn
            
            # Pad current sequence length to multiple of 8 for FlashAttention
            # We pad the input 'x' (next_token_map) for the forward pass
            x = next_token_map
            B_x, L_x, C_x = x.shape
            
            # Create mask for valid tokens (all ones initially)
            # We use the same dtype as the model expects for masks (usually float or bool, let's check forward)
            # In forward: padding_mask is ones/zeros.
            x_mask = torch.ones(B_x, L_x, device=x.device)
            
            # Pad x and mask to multiple of 8
            x_padded, x_mask_padded = self.padding_manager.pad_to_multiple(x, x_mask)
            padded_L = x_padded.shape[1]
            
            # Create attention bias for the padded sequence
            # We pass the padded mask and the padded length
            attn_bias_inference = self._get_attn_bias_for_masking(x_mask_padded, 0, padded_L, training=False)
            attn_bias_inference = attn_bias_inference.to(dtype=x.dtype)

            # Forward pass with padded input
            cond_BD_or_gss = self.shared_ada_lin(cond_BD)
            
            # We run the blocks on the padded input
            # The output will also be padded
            h = x_padded
            for b in self.blocks:
                h = b(x=h, cond_BD=cond_BD_or_gss, attn_bias=attn_bias_inference)
            
            # Get logits from the output
            # We only care about the valid part (up to L_x)
            logits_BlV = self.get_logits(h, cond_BD)
            
            # Truncate logits to remove padding
            logits_BlV = logits_BlV[:, :L_x, :]
            
            # Apply CFG
            t = cfg * ratio
            logits_BlV = (1+t) * logits_BlV[:B] - t * logits_BlV[B:]

            # Sample from the correct positions
            if si == 0:
                valid_logits = logits_BlV[:, cur_L-1:cur_L, :]  # BOS predicts first patch
            else:
                valid_logits = logits_BlV[:, last_L:cur_L, :]   # Previous patch predicts next
                
            idx_Bl = sample_with_top_k_top_p_(valid_logits, rng=rng, top_k=top_k, top_p=top_p, num_samples=1)[:, :, 0]
            
            if not more_smooth:
                h_BChw = self.vae_quant_proxy[0].embedding(idx_Bl)
            else:
                gum_t = max(0.27 * (1 - ratio * 0.95), 0.005)
                h_BChw = gumbel_softmax_with_rng(valid_logits.mul(1 + ratio), tau=gum_t, hard=False, dim=-1, rng=rng) @ self.vae_quant_proxy[0].embedding.weight.unsqueeze(0)
            
            
            # FIXED: Handle first iteration specially - only use BOS token for generation
            if si == 0:  # First iteration: only BOS token predicts
                h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.Cvae, 1, 1)
            else:  # Subsequent iterations: use new tokens as usual
                h_BChw = h_BChw.transpose_(1, 2).reshape(B, self.Cvae, pn, pn)
                
            # Get next autoregressive input from VAE
            f_hat, vae_next_tokens = self.vae_quant_proxy[0].get_next_autoregressive_input(si, len(self.patch_nums_w_input), f_hat, h_BChw)
            
            if si != self.num_stages_minus_1:  # Prepare for next stage
                # Convert VAE output to token embeddings
                vae_next_tokens = vae_next_tokens.view(B, self.Cvae, -1).transpose(1, 2)
                vae_next_tokens = self.word_embed(vae_next_tokens) + lvl_pos[:, cur_L:cur_L + self.patch_nums_w_input[si+1] ** 2]
                vae_next_tokens = vae_next_tokens.repeat(2, 1, 1)  # CFG
                
                # CRITICAL: Build next_token_map by concatenating existing sequence + new tokens
                # We use the unpadded 'next_token_map' (which is 'x') and append new tokens
                next_token_map = torch.cat([x, vae_next_tokens], dim=1)
        
        # TODO: remove this
        # for b in self.blocks: b.attn.kv_caching(False)
        # de-normalize, from [-1, 1] to [0, 1]
        recon = self.vae_proxy[0].fhat_to_img(f_hat).add_(1).mul_(0.5) # tensor shape [B, 3, H, W]
        # restore the original RNG state if needed
        if g_seed is not None:
            self.rng.set_state(orig_state)
        return recon
    
    def forward(self, label_B: FeatureBatch, x_BLCv_wo_first_l: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            label_B: Either class index or tuple of (text_features, vision_features)
            x_BLCv_wo_first_l: Teacher forcing input (B, L-first_l, Cvae)
        Returns:
            logits: (B, L, V) where V is vocab_size
        """
        # TODO: support FlashAttention padding (multiple of 8) at EVERY step
        # TODO: use the new per-feature mapper

        bg, ed = self.begin_ends[self.prog_si] if self.prog_si >= 0 else (0, self.L)
        B = x_BLCv_wo_first_l.shape[0]
        with torch.amp.autocast('cuda', enabled=False):
            
            if self.approach == 'concept':
                # Handle both dict and list formats for backwards compatibility
                if not isinstance(label_B, FeatureBatch): raise ValueError(f"label_B must be a dict or list for 'concept' approach, got {type(label_B)}")
                
                # New format: nested dict structure
                feature_data, padding_masks = label_B.to_feature_mapper_format()
                
                if not feature_data:
                    raise ValueError("No feature data provided in label_B")
                
                # Apply dropout mask
                mask = torch.rand(B, device=next(iter(feature_data.values())).device) < self.cond_drop_rate 
                
                # Call feature mapper with return_tensors=True to get concatenated output
                token_embeddings, padding_mask = self.feature_mapper(
                    feature_data, 
                    padding_masks,
                    mask,  # dropout mask
                    # return_dict=False,
                    # return_tensors=True
                )

                # Check that token count matches raw token count + BOS BEFORE padding
                raw_token_count = self.feature_mapper.get_initial_patch_size()
                expected_tokens = self.feature_mapper.get_total_tokens_with_bos()
                actual_tokens = token_embeddings.shape[1]
                if actual_tokens != expected_tokens:
                    raise ValueError(f"Token count mismatch: feature_mapper returned {actual_tokens} tokens, "
                                   f"but should return {raw_token_count} raw tokens + 1 BOS = {expected_tokens} tokens before padding. "
                                   f"After padding, this becomes {self.first_l} tokens (sqrt={self.input_sqrt_size}).")
                
                # Stage 1: Pad input to perfect square with BOS placement logic
                token_embeddings, padding_mask, sqrt_size = self.padding_manager.pad_input_to_sqrt(token_embeddings, padding_mask, has_bos=True)
                
                # Verify sqrt_size matches our expectation
                if sqrt_size != self.input_sqrt_size:
                    raise ValueError(f"Input sqrt size mismatch: got {sqrt_size}, expected {self.input_sqrt_size}")
                
                # Verify final token count matches self.first_l
                if token_embeddings.shape[1] != self.first_l:
                    raise ValueError(f"Padded token count mismatch: got {token_embeddings.shape[1]}, expected {self.first_l}")
                
                # mean pooling over the sequence length, consider the padding tokens
                cond_BD = (token_embeddings * padding_mask.unsqueeze(-1)).sum(dim=1) / padding_mask.sum(dim=1, keepdim=True)
                sos = token_embeddings
            elif self.approach == 'class':  # class embedding case
                label_B = torch.where(torch.rand(B, device=label_B.device) < self.cond_drop_rate, self.num_classes, label_B)
                sos = cond_BD = self.class_emb(label_B)
                padding_mask = torch.ones(B, device=sos.device)
                sos = sos.unsqueeze(1)

            else:
                raise NotImplementedError(f'{self.approach} is not implemented')    
            # Add positional embeddings
            sos = sos.expand(B, self.first_l, -1) + self.pos_start.expand(B, self.first_l, -1)
            if self.prog_si == 0: x_BLC = sos
            else: 
                # Concatenate input tokens with generated tokens
                generated_tokens = self.word_embed(x_BLCv_wo_first_l.float())
                x_BLC = torch.cat((sos, generated_tokens), dim=1)
                
                # Stage 2: Pad full sequence to multiple of 8 for FlashAttention
                x_BLC, padding_mask = self.padding_manager.pad_full_sequence(
                    sos, padding_mask, generated_tokens
                )
            # TODO: add here also the "modality_1LC"
            x_BLC[:, :ed] += self.lvl_embed(self.lvl_1L[:, :ed].expand(B, -1)) + self.pos_1LC[:, :ed] # lvl: BLC;  pos: 1LC
        
        cond_BD_or_gss = self.shared_ada_lin(cond_BD)
        
        # hack: get the dtype if mixed precision is used
        temp = x_BLC.new_ones(8, 8)
        main_type = torch.matmul(temp, temp).dtype
        
        x_BLC = x_BLC.to(dtype=main_type)
        cond_BD_or_gss = cond_BD_or_gss.to(dtype=main_type)
        
        # Check if we can use Flash Attention Varlen for evaluation
        # We need to be in eval mode, have flash attention, and have padding mask
        use_flash_varlen = (not self.training) and (padding_mask is not None) and \
                           hasattr(self.blocks[0].attn, 'using_flash') and self.blocks[0].attn.using_flash
        
        if use_flash_varlen:
            # Fast Evaluation Mode
            if not hasattr(self, '_logged_fast_eval'):
                print(f"[VAR] Using Flash Attention Varlen for evaluation! 🚀")
                self._logged_fast_eval = True

            # 1. Compute cu_seqlens
            seqlens = padding_mask.sum(dim=1, dtype=torch.int32)
            cu_seqlens = torch.cat([torch.zeros(1, dtype=torch.int32, device=x_BLC.device), 
                                    torch.cumsum(seqlens, dim=0, dtype=torch.int32)])
            max_seqlen = seqlens.max().item()
            
            # Determine target dtype for Flash Attention
            target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            
            with torch.amp.autocast('cuda', enabled=True, dtype=target_dtype):
                # 2. Pack x_BLC to x_NC
                x_NC = x_BLC[padding_mask.bool()]
                
                # 3. Expand cond_BD_or_gss to cond_NC
                cond_NC = cond_BD_or_gss.repeat_interleave(seqlens, dim=0)
                
                # 4. Run blocks
                for i, b in enumerate(self.blocks):
                    x_NC = b(x=x_NC, cond_BD=cond_NC, attn_bias=None, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
                
            # 5. Unpack x_NC back to x_BLC
            x_out = torch.zeros_like(x_BLC)
            x_out[padding_mask.bool()] = x_NC.to(dtype=x_BLC.dtype) # Cast back to original dtype
            x_BLC = x_out
            
        else:
            # Standard Mode (Training or No Flash Attn)
            if not self.training and not hasattr(self, '_logged_std_eval'):
                print(f"[VAR] Using Standard Attention for evaluation (Slow) 🐢")
                print(f"      Reason: training={self.training}, mask={padding_mask is not None}")
                if hasattr(self.blocks[0].attn, 'using_flash'):
                    print(f"      Flash available in block: {self.blocks[0].attn.using_flash}")
                else:
                    print(f"      Flash available in block: False (attr missing)")
                self._logged_std_eval = True

            attn_bias = self._get_attn_bias_for_masking(padding_mask, 0, self.padded_L)
            attn_bias = attn_bias.to(dtype=main_type)
            
            AdaLNSelfAttn.forward
            for i, b in enumerate(self.blocks):
                x_BLC = b(x=x_BLC, cond_BD=cond_BD_or_gss, attn_bias=attn_bias)
        
        x_BLC = self.get_logits(x_BLC.float(), cond_BD)
        
        if self.prog_si == 0:
            if isinstance(self.word_embed, nn.Linear):
                x_BLC[0, 0, 0] += self.word_embed.weight[0, 0] * 0 + self.word_embed.bias[0] * 0
            else:
                s = 0
                for p in self.word_embed.parameters():
                    if p.requires_grad:
                        s += p.view(-1)[0] * 0
                x_BLC[0, 0, 0] += s
        return x_BLC, padding_mask    # logits BLV, V is vocab_size
    
    def init_weights(self, init_adaln=0.5, init_adaln_gamma=1e-5, init_head=0.02, init_std=0.02, conv_std_or_gain=0.02):
        if init_std < 0: init_std = (1 / self.C / 3) ** 0.5     # init_std < 0: automated
        
        print(f'[init_weights] {type(self).__name__} with {init_std=:g}')
        for m in self.modules():
            with_weight = hasattr(m, 'weight') and m.weight is not None
            with_bias = hasattr(m, 'bias') and m.bias is not None
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if with_bias: m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if m.padding_idx is not None: m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
                if with_weight: m.weight.data.fill_(1.)
                if with_bias: m.bias.data.zero_()
            # conv: VAR has no conv, only VQVAE has conv
            elif isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                if conv_std_or_gain > 0: nn.init.trunc_normal_(m.weight.data, std=conv_std_or_gain)
                else: nn.init.xavier_normal_(m.weight.data, gain=-conv_std_or_gain)
                if with_bias: m.bias.data.zero_()
        
        if init_head >= 0:
            if isinstance(self.head, nn.Linear):
                self.head.weight.data.mul_(init_head)
                self.head.bias.data.zero_()
            elif isinstance(self.head, nn.Sequential):
                self.head[-1].weight.data.mul_(init_head)
                self.head[-1].bias.data.zero_()
        
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(init_adaln)
            if hasattr(self.head_nm.ada_lin[-1], 'bias') and self.head_nm.ada_lin[-1].bias is not None:
                self.head_nm.ada_lin[-1].bias.data.zero_()
        
        depth = len(self.blocks)
        for block_idx, sab in enumerate(self.blocks):
            sab: AdaLNSelfAttn
            sab.attn.proj.weight.data.div_(math.sqrt(2 * depth))
            sab.ffn.fc2.weight.data.div_(math.sqrt(2 * depth))
            if hasattr(sab.ffn, 'fcg') and sab.ffn.fcg is not None:
                nn.init.ones_(sab.ffn.fcg.bias)
                nn.init.trunc_normal_(sab.ffn.fcg.weight, std=1e-5)
            if hasattr(sab, 'ada_lin'):
                sab.ada_lin[-1].weight.data[2*self.C:].mul_(init_adaln)
                sab.ada_lin[-1].weight.data[:2*self.C].mul_(init_adaln_gamma)
                if hasattr(sab.ada_lin[-1], 'bias') and sab.ada_lin[-1].bias is not None:
                    sab.ada_lin[-1].bias.data.zero_()
            elif hasattr(sab, 'ada_gss'):
                sab.ada_gss.data[:, :, 2:].mul_(init_adaln)
                sab.ada_gss.data[:, :, :2].mul_(init_adaln_gamma)
    
    def extra_repr(self):
        return f'drop_path_rate={self.drop_path_rate:g}'

    def adapt_weights(self, checkpoint_path):
        """Initialize VAR weights with intelligent padding of previous weights"""
        old_state = torch.load(checkpoint_path, map_location='cpu')
        new_state = self.state_dict()
        
        # For each mismatched parameter
        for name, param in old_state.items():
            if name not in new_state:
                continue
                
            if 'pos_start' in name:
                # Repeat for 3x3=9 tokens
                new_state[name] = param.repeat(1, 3*3, 1)
            
            elif any(x in name for x in ['pos_1LC', 'lvl_1L']):
                # Pad the sequence dimension
                old_size = param.size(1)
                new_size = new_state[name].size(1)
                new_param = torch.zeros_like(new_state[name])
                new_param[:, :old_size] = param
                new_state[name] = new_param
                
            elif 'attn_bias_for_masking' in name:
                # TODO: fix these hard-coded values
                
                old_size = param.size(2)
                new_size = new_state[name].size(2)
                new_param = torch.zeros_like(new_state[name])
                
                # Copy the old attention pattern to the bottom-right
                new_param[:, :, (new_size-old_size):, (new_size-old_size):] = param
                
                # Copy the first element to the top-left 3x3
                first_element = param[:, :, 0:1, 0:1]
                new_param[:, :, :3, :3] = first_element.expand(-1, -1, 3, 3)
                
                new_state[name] = new_param
            
            else:
                # For matching parameters, copy directly
                new_state[name] = param
            
        print("Initialized VAR weights with padded previous checkpoint")
        self.load_state_dict(new_state)

class VARHF(VAR, PyTorchModelHubMixin):
            # repo_url="https://github.com/FoundationVision/VAR",
            # tags=["image-generation"]):
    def __init__(
        self,
        vae_kwargs,
        num_classes=1000, depth=16, embed_dim=1024, num_heads=16, mlp_ratio=4., drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
        norm_eps=1e-6, shared_aln=False, cond_drop_rate=0.1,
        attn_l2_norm=False,
        patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),   # 10 steps by default
        flash_if_available=True, fused_if_available=True,
        approach=None,
    ):
        vae_local = VQVAE(**vae_kwargs)
        super().__init__(
            vae_local=vae_local,
            num_classes=num_classes, depth=depth, embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate,
            norm_eps=norm_eps, shared_aln=shared_aln, cond_drop_rate=cond_drop_rate,
            attn_l2_norm=attn_l2_norm,
            patch_nums=patch_nums,
            flash_if_available=flash_if_available, fused_if_available=fused_if_available,
            approach=approach,
        )
