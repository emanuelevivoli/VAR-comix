#!/usr/bin/env python3
"""
Padding manager for sequence features
Handles padding of variable-length sequences to fixed batch sizes
"""

import torch
from typing import Dict, Tuple, List
import math

from .feature_config import FeatureConfig, FeatureSpec


class PaddingManager:
    """Manages padding of sequence features for batching"""
    
    def __init__(self, feature_config: FeatureConfig):
        self.feature_config = feature_config
        self.feature_specs = feature_config.get_feature_specs()
        
        # Determine max sequence lengths for each feature type
        self.max_seq_lengths = self._get_max_sequence_lengths()
        
        print(f"🔧 PaddingManager initialized:")
        for feature_id, max_len in self.max_seq_lengths.items():
            print(f"   - {feature_id}: max_seq_len = {max_len}")
    
    def _get_max_sequence_lengths(self) -> Dict[str, int]:
        """Get maximum sequence lengths for each feature type"""
        max_lengths = {}
        
        for feature_id, spec in self.feature_specs.items():
            if spec.category == "txt":
                if spec.granularity in ["seq"]:  # Sequence features
                    max_lengths[feature_id] = 25  # Max sentences
                else:  # CLS, mean, etc. - single token
                    max_lengths[feature_id] = 1
            elif spec.category == "img":
                max_lengths[feature_id] = 1  # Images are always single token
        
        return max_lengths
    
    def pad_feature_batch(self, feature_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Pad all features in a batch to consistent sequence lengths
        
        Args:
            feature_dict: Dict of {feature_id: tensor} where tensors can be:
                - [B, seq_len, dim] for sequence features
                - [B, 1, dim] for single-token features
        
        Returns:
            Dict of {feature_id: padded_tensor} where all tensors are [B, max_seq_len, dim]
        """
        padded_features = {}
        
        for feature_id, tensor in feature_dict.items():
            if tensor.dim() != 3:
                raise ValueError(f"Expected 3D tensor [B, seq_len, dim] for {feature_id}, got {tensor.shape}")
            
            batch_size, current_seq_len, feature_dim = tensor.shape
            
            # Use configured max length or current batch max length
            if feature_id in self.max_seq_lengths:
                max_seq_len = self.max_seq_lengths[feature_id]
            else:
                # For unknown features, use current sequence length (no padding needed)
                max_seq_len = current_seq_len
            
            if current_seq_len == max_seq_len:
                # Already correct length
                padded_features[feature_id] = tensor
            elif current_seq_len < max_seq_len:
                # Need padding
                padding_size = max_seq_len - current_seq_len
                padding = torch.zeros(batch_size, padding_size, feature_dim, 
                                    device=tensor.device, dtype=tensor.dtype)
                padded_tensor = torch.cat([tensor, padding], dim=1)
                padded_features[feature_id] = padded_tensor
            else:
                # Need truncation
                print(f"WARNING: Truncating {feature_id} from {current_seq_len} to {max_seq_len}")
                padded_features[feature_id] = tensor[:, :max_seq_len, :]
        
        return padded_features
    
    def pad_feature_batch_dynamic(self, feature_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Pad all features in a batch to the maximum length within the batch (dynamic padding)
        This is useful when different batches have different maximum sequence lengths
        
        Args:
            feature_dict: Dict of {feature_id: tensor} where tensors are [B, seq_len, dim]
        
        Returns:
            Dict of {feature_id: padded_tensor} where all tensors have consistent seq_len within the batch
        """
        padded_features = {}
        
        for feature_id, tensor in feature_dict.items():
            if tensor.dim() != 3:
                raise ValueError(f"Expected 3D tensor [B, seq_len, dim] for {feature_id}, got {tensor.shape}")
            
            batch_size, current_seq_len, feature_dim = tensor.shape
            
            # For sequence features, we might want to pad to the configured max length
            # For non-sequence features, keep as-is
            if feature_id in self.feature_specs and self.feature_specs[feature_id].granularity == "seq":
                max_seq_len = self.max_seq_lengths.get(feature_id, current_seq_len)
                
                if current_seq_len < max_seq_len:
                    # Need padding
                    padding_size = max_seq_len - current_seq_len
                    padding = torch.zeros(batch_size, padding_size, feature_dim, 
                                        device=tensor.device, dtype=tensor.dtype)
                    padded_tensor = torch.cat([tensor, padding], dim=1)
                    padded_features[feature_id] = padded_tensor
                elif current_seq_len > max_seq_len:
                    # Need truncation
                    padded_features[feature_id] = tensor[:, :max_seq_len, :]
                else:
                    # Already correct length
                    padded_features[feature_id] = tensor
            else:
                # Non-sequence feature, keep as-is
                padded_features[feature_id] = tensor
        
        return padded_features
    
    def create_padding_masks(self, feature_dict: Dict[str, torch.Tensor], 
                           original_lengths: Dict[str, torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Create padding masks for features
        
        Args:
            feature_dict: Dict of padded feature tensors
            original_lengths: Dict of original sequence lengths per batch item
        
        Returns:
            Dict of {feature_id: mask} where mask is [B, seq_len] with 1 for valid, 0 for padding
        """
        masks = {}
        
        for feature_id, tensor in feature_dict.items():
            batch_size, seq_len, _ = tensor.shape
            
            if original_lengths and feature_id in original_lengths:
                # Create mask based on original lengths
                lengths = original_lengths[feature_id]  # [B]
                mask = torch.zeros(batch_size, seq_len, device=tensor.device)
                for i, length in enumerate(lengths):
                    mask[i, :length] = 1
            else:
                # Default: all tokens are valid (for single-token features)
                if feature_id in self.max_seq_lengths and self.max_seq_lengths[feature_id] == 1:
                    mask = torch.ones(batch_size, seq_len, device=tensor.device)
                else:
                    # For sequence features without length info, assume all valid
                    mask = torch.ones(batch_size, seq_len, device=tensor.device)
            
            masks[feature_id] = mask
        
        return masks
    
    def pad_to_square_for_attention(self, embeddings: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Pad embeddings to perfect square for 2D attention patterns
        
        Args:
            embeddings: [B, seq_len, dim] - concatenated features with BOS
            mask: [B, seq_len] - attention mask
        
        Returns:
            Tuple of (padded_embeddings, padded_mask, sqrt_size)
        """
        batch_size, seq_len, dim = embeddings.shape
        
        # Calculate the next perfect square
        sqrt_size = math.ceil(math.sqrt(seq_len))
        square_size = sqrt_size ** 2
        
        if square_size == seq_len:
            # Already a perfect square
            return embeddings, mask, sqrt_size
        
        # Create padding
        padding_size = square_size - seq_len
        embedding_padding = torch.zeros(batch_size, padding_size, dim, 
                                      device=embeddings.device, dtype=embeddings.dtype)
        mask_padding = torch.zeros(batch_size, padding_size, 
                                 device=mask.device, dtype=mask.dtype)
        
        # Concatenate padding
        padded_embeddings = torch.cat([embeddings, embedding_padding], dim=1)
        padded_mask = torch.cat([mask, mask_padding], dim=1)
        
        return padded_embeddings, padded_mask, sqrt_size
    
    def pad_input_to_multiple_of_4_sqrt(self, embeddings: torch.Tensor, padding_mask: torch.Tensor, has_bos: bool = False) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Pad input embeddings such that the square root of the sequence length is a multiple of 4.
        This ensures that the sequence length is a perfect square AND divisible by 16 (and thus 8).
        
        Args:
            embeddings: [B, seq_len, dim]
            padding_mask: [B, seq_len]
            has_bos: If True, ensures BOS stays at the end
            
        Returns:
            Tuple of (padded_embeddings, padded_mask, sqrt_size)
        """
        B, seq_len, dim = embeddings.shape
        
        # Calculate the next perfect square whose sqrt is a multiple of 4
        # sqrt_size must be in [4, 8, 12, 16, ...]
        current_sqrt = math.ceil(math.sqrt(seq_len))
        target_sqrt = ((current_sqrt + 3) // 4) * 4
        
        # Ensure we don't shrink (though the math above guarantees target_sqrt >= current_sqrt)
        if target_sqrt < current_sqrt:
            target_sqrt += 4
            
        square_size = target_sqrt ** 2
        
        if square_size == seq_len:
            return embeddings, padding_mask, target_sqrt
            
        # Create padding
        padding_size = square_size - seq_len
        embedding_padding = torch.zeros(B, padding_size, dim, device=embeddings.device, dtype=embeddings.dtype)
        mask_padding = torch.zeros(B, padding_size, device=padding_mask.device, dtype=padding_mask.dtype)
        
        if has_bos:
            # Extract BOS token (last token)
            feature_tokens = embeddings[:, :-1, :]  # [B, seq_len-1, dim]
            bos_token = embeddings[:, -1:, :]       # [B, 1, dim]
            
            feature_mask = padding_mask[:, :-1]     # [B, seq_len-1]
            bos_mask = padding_mask[:, -1:]         # [B, 1]
            
            # Concatenate: [features, padding, bos]
            padded_embeddings = torch.cat([feature_tokens, embedding_padding, bos_token], dim=1)
            padded_mask = torch.cat([feature_mask, mask_padding, bos_mask], dim=1)
        else:
            # Concatenate at end
            padded_embeddings = torch.cat([embeddings, embedding_padding], dim=1)
            padded_mask = torch.cat([padding_mask, mask_padding], dim=1)
            
        return padded_embeddings, padded_mask, target_sqrt

    def pad_input_to_sqrt(self, embeddings: torch.Tensor, padding_mask: torch.Tensor, has_bos: bool = False) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Pad input embeddings such that it has a int square root, ensuring that the sequence length is a perfect square.
        
        Args:
            embeddings: [B, seq_len, dim]
            padding_mask: [B, seq_len]
            has_bos: If True, ensures BOS stays at the end
            
        Returns:
            Tuple of (padded_embeddings, padded_mask, sqrt_size)
        """
        B, seq_len, dim = embeddings.shape
        
        # Calculate the next perfect square
        target_sqrt = math.ceil(math.sqrt(seq_len))
        square_size = target_sqrt ** 2
        
        if square_size == seq_len:
            return embeddings, padding_mask, target_sqrt
            
        # Create padding
        padding_size = square_size - seq_len
        embedding_padding = torch.zeros(B, padding_size, dim, device=embeddings.device, dtype=embeddings.dtype)
        mask_padding = torch.zeros(B, padding_size, device=padding_mask.device, dtype=padding_mask.dtype)
        
        if has_bos:
            # Extract BOS token (last token)
            feature_tokens = embeddings[:, :-1, :]  # [B, seq_len-1, dim]
            bos_token = embeddings[:, -1:, :]       # [B, 1, dim]
            
            feature_mask = padding_mask[:, :-1]     # [B, seq_len-1]
            bos_mask = padding_mask[:, -1:]         # [B, 1]
            
            # Concatenate: [features, padding, bos]
            padded_embeddings = torch.cat([feature_tokens, embedding_padding, bos_token], dim=1)
            padded_mask = torch.cat([feature_mask, mask_padding, bos_mask], dim=1)
        else:
            # Concatenate at end
            padded_embeddings = torch.cat([embeddings, embedding_padding], dim=1)
            padded_mask = torch.cat([padding_mask, mask_padding], dim=1)
            
        return padded_embeddings, padded_mask, target_sqrt

    def pad_full_sequence(self, input_embeddings: torch.Tensor, input_mask: torch.Tensor,
                         generated_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad the full sequence (input + generated tokens) to multiple of 8.
        
        Args:
            input_embeddings: [B, input_len, dim] - padded input tokens
            input_mask: [B, input_len] - mask for input tokens
            generated_embeddings: [B, gen_len, dim] - generated tokens
            
        Returns:
            Tuple of (full_padded_embeddings, full_padded_mask)
        """
        B, input_len, dim = input_embeddings.shape
        gen_len = generated_embeddings.shape[1]
        
        # Concatenate input and generated
        full_embeddings = torch.cat([input_embeddings, generated_embeddings], dim=1)
        
        # Create mask for generated tokens (all valid)
        gen_mask = torch.ones(B, gen_len, device=input_mask.device, dtype=input_mask.dtype)
        full_mask = torch.cat([input_mask, gen_mask], dim=1)
        
        # Pad to multiple of 8
        return self.pad_to_multiple(full_embeddings, full_mask)
    
    def pad_to_multiple(self, embeddings: torch.Tensor, padding_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad embeddings and mask to be a multiple of 8 in the sequence dimension.
        """
        B, seq_len, dim = embeddings.shape
        multiple = 8  # Hardcoded for FlashAttention
        
        padded_len = ((seq_len + multiple - 1) // multiple) * multiple
        
        if padded_len == seq_len:
            return embeddings, padding_mask
            
        padding_size = padded_len - seq_len
        embedding_padding = torch.zeros(B, padding_size, dim, device=embeddings.device, dtype=embeddings.dtype)
        mask_padding = torch.zeros(B, padding_size, device=padding_mask.device, dtype=padding_mask.dtype)
        
        padded_embeddings = torch.cat([embeddings, embedding_padding], dim=1)
        padded_mask = torch.cat([padding_mask, mask_padding], dim=1)
        
        return padded_embeddings, padded_mask

    def get_feature_info(self) -> Dict[str, Dict[str, int]]:
        """Get information about feature dimensions and sequence lengths"""
        info = {}
        for feature_id, spec in self.feature_specs.items():
            info[feature_id] = {
                'hidden_dim': spec.hidden_dim,
                'max_seq_len': self.max_seq_lengths[feature_id],
                'num_tokens': spec.num_tokens
            }
        return info
