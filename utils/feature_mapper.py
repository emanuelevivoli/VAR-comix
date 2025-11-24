#!/usr/bin/env python3
"""
Feature mapper - neural network component (part of the model)
Maps different feature types to a common embedding space
"""

import torch
import torch.nn as nn
import math
from typing import Dict, Any, Tuple

from utils.feature_config import FeatureConfig, FeatureSpec

def move_to_device(data, device, non_blocking=True):
    """
    Recursively move any nested data structure containing tensors to the specified device.
    
    Args:
        data: Input data (tensor, list, dict, tuple, or any nested combination)
        device: Target device
        non_blocking: Whether to use non_blocking transfer
    
    Returns:
        Data structure with all tensors moved to device, preserving original structure
    """
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=non_blocking)
    elif isinstance(data, list):
        return [move_to_device(item, device, non_blocking) for item in data]
    elif isinstance(data, dict):
        return {key: move_to_device(value, device, non_blocking) for key, value in data.items()}
    elif isinstance(data, tuple):
        return tuple(move_to_device(item, device, non_blocking) for item in data)
    else:
        # For any other type (int, float, str, etc.), return as-is
        return data

class TokenMapper(nn.Module):
    """Individual mapper for a specific feature type"""
    def __init__(self, in_dim, out_dim, dropout=0.1, identifier=None):
        super().__init__()
        h_dim = (in_dim + out_dim) // 2
        self.layers = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(h_dim, out_dim),
        )
        self.identifier = identifier or f"mapper_{in_dim}_to_{out_dim}"
        self.in_dim = in_dim
        self.out_dim = out_dim

    def init_weights(self, init_std: float = 0.02):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight.data, mean=0, std=init_std)
                if layer.bias is not None:
                    layer.bias.data.zero_()
        return self

    def forward(self, x):
        return self.layers(x)
    
    def __repr__(self):
        return f"TokenMapper({self.identifier}: {self.in_dim} -> {self.out_dim})"


class FeatureMapper(nn.Module):
    """
    Feature mapper that projects all features to common embedding space
    This is part of the model, not the dataloader
    """
    
    def __init__(self, feature_config: FeatureConfig, output_dim: int):
        super().__init__()
        
        self.feature_config = feature_config
        self.output_dim = output_dim
        
        # Get feature specifications
        feature_specs = feature_config.get_feature_specs()
        
        self.mappers = nn.ModuleDict()
        self.placeholders = nn.ParameterDict()
        
        for feature_id, spec in feature_specs.items():
            safe_key = feature_id.replace('.', '_')
            
            # Create mapper
            self.mappers[safe_key] = TokenMapper(
                in_dim=spec.hidden_dim, 
                out_dim=output_dim, 
                identifier=feature_id
            )
            
            # Create placeholder for unconditional generation
            if spec.num_tokens > 1:
                placeholder_shape = (1, spec.num_tokens, spec.hidden_dim)
            else:
                placeholder_shape = (1, 1, spec.hidden_dim)
            
            self.placeholders[safe_key] = nn.Parameter(torch.randn(*placeholder_shape))
            
            print(f"[FeatureMapper] Added {feature_id}: {spec.hidden_dim}D -> {output_dim}D, {spec.num_tokens} tokens")
        
        # BOS token
        self.bos_token = nn.Parameter(torch.randn(1, 1, output_dim))
        print(f"[FeatureMapper] Added BOS token: 1 token, {output_dim}D")
        
        print(f"[FeatureMapper] Initialized with {len(self.mappers)} feature mappers")
    
    def init_weights(self, init_std: float = 0.02):
        """Initialize all mapper weights"""
        for mapper in self.mappers.values():
            mapper.init_weights(init_std)
        
        # Initialize BOS token
        nn.init.trunc_normal_(self.bos_token.data, mean=0, std=init_std)
    
    def forward(self, feature_dict: Dict[str, torch.Tensor], padding_masks: Dict[str, torch.Tensor], dropout_mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through feature mappers
        
        Args:
            feature_dict: Dict of {feature_id: tensor} from collator
            padding_masks: Dict of {feature_id: mask} from collator
            dropout_mask: Optional dropout mask for training
            
        Returns:
            embeddings: [B, total_seq_len+1, output_dim] (including BOS)
            mask: [B, total_seq_len+1] 
        """
        if not feature_dict:
            raise ValueError("No features provided")
        
        batch_size = next(iter(feature_dict.values())).shape[0]
        mapped_features = []
        mapped_masks = []
        
        # Process each feature type
        for feature_id, features in feature_dict.items():
            safe_key = feature_id.replace('.', '_')
            
            if safe_key not in self.mappers:
                print(f"WARNING: No mapper found for {feature_id}, skipping")
                continue
                
            mapper = self.mappers[safe_key]
            placeholder = self.placeholders[safe_key]
            
            # Get padding mask for this feature
            # If not provided, assume all tokens are valid
            mask = padding_masks.get(feature_id)
            if mask is None:
                mask = torch.ones(features.shape[0], features.shape[1], device=features.device)
            
            # Ensure batch dimension matches
            if features.shape[0] != batch_size:
                # Expand single sample to batch size
                features = features.expand(batch_size, -1, -1)
                mask = mask.expand(batch_size, -1)
            
            # Map features
            mapped = mapper(features)
            
            # Apply dropout if needed
            if dropout_mask is not None:
                placeholder_expanded = placeholder.expand(batch_size, -1, -1)
                placeholder_mapped = mapper(placeholder_expanded)
                dropout_expanded = dropout_mask.view(-1, 1, 1)
                mapped = torch.where(dropout_expanded, placeholder_mapped, mapped)
                
                # TODO: check this
                # Re-use the original mask (assuming placeholder has same length as original input).
                # mask = torch.where(dropout_mask.unsqueeze(1), torch.ones_like(mask), mask)
            
            mapped_features.append(mapped)
            mapped_masks.append(mask)
        
        # Concatenate all features
        if mapped_features:
            all_features = torch.cat(mapped_features, dim=1)  # [B, total_seq_len, output_dim]
            all_masks = torch.cat(mapped_masks, dim=1)        # [B, total_seq_len]
        else:
            device = next(self.parameters()).device
            all_features = torch.empty(batch_size, 0, self.output_dim, device=device)
            all_masks = torch.empty(batch_size, 0, device=device)
        
        # Add BOS token at the end
        bos_tokens = self.bos_token.expand(batch_size, -1, -1)  # [B, 1, output_dim]
        bos_mask = torch.ones(batch_size, 1, device=all_masks.device, dtype=all_masks.dtype)  # [B, 1]
        
        final_features = torch.cat([all_features, bos_tokens], dim=1)  # [B, total_seq_len+1, output_dim]
        final_mask = torch.cat([all_masks, bos_mask], dim=1)          # [B, total_seq_len+1]
        
        return final_features, final_mask
    
    def get_unconditional_embeddings(self, batch_size: int, 
                                   feature_data: Dict[str, torch.Tensor] = None,
                                   padding_masks: Dict[str, torch.Tensor] = None,
                                   return_dict: bool = False,
                                   return_tensors: bool = True,
                                   device: torch.device = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate unconditional embeddings using placeholders"""
        if device is None:
            device = next(self.parameters()).device
            
        mapped_features = []
        mapped_masks = []
        
        feature_specs = self.feature_config.get_feature_specs()
        
        for feature_id, spec in feature_specs.items():
            safe_key = feature_id.replace('.', '_')
            
            if safe_key not in self.mappers:
                continue
                
            mapper = self.mappers[safe_key]
            placeholder = self.placeholders[safe_key]
            
            # Expand placeholder to batch size
            placeholder_expanded = placeholder.expand(batch_size, -1, -1)
            
            # Map through the feature-specific mapper
            mapped_placeholder = mapper(placeholder_expanded)
            
            # TODO: check this
            # Create unconditional mask (all tokens active for simplicity, assuming placeholders have correct length)
            unconditional_mask = torch.ones(batch_size, placeholder_expanded.shape[1], device=device)
            
            mapped_features.append(mapped_placeholder)
            mapped_masks.append(unconditional_mask)
        
        # Concatenate all features
        if mapped_features:
            all_features = torch.cat(mapped_features, dim=1)
            all_masks = torch.cat(mapped_masks, dim=1)
        else:
            all_features = torch.empty(batch_size, 0, self.output_dim, device=device)
            all_masks = torch.empty(batch_size, 0, device=device)
        
        # Add BOS token
        bos_tokens = self.bos_token.expand(batch_size, -1, -1)
        bos_mask = torch.ones(batch_size, 1, device=device)
        
        final_features = torch.cat([all_features, bos_tokens], dim=1)
        final_mask = torch.cat([all_masks, bos_mask], dim=1)
        
        return final_features, final_mask
    
    def get_total_tokens_with_bos(self) -> int:
        """Get total number of tokens (including BOS)"""
        return self.feature_config.get_total_tokens() + 1  # +1 for BOS
    
    def get_initial_patch_size(self) -> int:
        """
        Get initial patch size for VAR model compatibility
        This replaces the old feature_manager.get_initial_patch_size()
        """
        total_tokens = self.get_total_tokens_with_bos()
        # Return square root of total tokens (rounded up) for 2D attention
        return math.ceil(math.sqrt(total_tokens))
    
    def get_padded_length(self, seq_len: int, multiple: int = 8) -> int:
        """
        Get padded length for FlashAttention compatibility (multiple of 8)
        This method is needed by VAR model for calculating padded sequence lengths
        
        Args:
            seq_len: Original sequence length
            multiple: Multiple to pad to (default 8 for FlashAttention)
            
        Returns:
            Padded sequence length (multiple of `multiple`)
        """
        return ((seq_len + multiple - 1) // multiple) * multiple
    
    def pad_embeddings_to_multiple(self, embeddings: torch.Tensor, 
                                 mask: torch.Tensor, multiple: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad embeddings and mask to be a multiple of `multiple` for FlashAttention
        
        Args:
            embeddings: [B, seq_len, dim]
            mask: [B, seq_len] 
            multiple: Multiple to pad to (default 8)
            
        Returns:
            Tuple of (padded_embeddings, padded_mask)
        """
        batch_size, seq_len, dim = embeddings.shape
        padded_len = self.get_padded_length(seq_len, multiple)
        
        if padded_len == seq_len:
            return embeddings, mask
            
        # Create padding
        padding_size = padded_len - seq_len
        embedding_padding = torch.zeros(batch_size, padding_size, dim, 
                                      device=embeddings.device, dtype=embeddings.dtype)
        mask_padding = torch.zeros(batch_size, padding_size, 
                                 device=mask.device, dtype=mask.dtype)
        
        # Concatenate
        padded_embeddings = torch.cat([embeddings, embedding_padding], dim=1)
        padded_mask = torch.cat([mask, mask_padding], dim=1)
        
        return padded_embeddings, padded_mask


class FeatureBatch:
    """
    Wrapper class for label_B that provides convenient access to batch size and preprocessing.
    
    Handles different label_B formats:
    - Nested dict: {'text': {'bert': {'features': tensor, 'padding_mask': tensor}}} (legacy)
    - Flat dict tuple: ({'txt.bert_cls': tensor, ...}, {'txt.bert_cls': mask, ...}) (new format)
    - List: [text_features, vision_features, text_mask, vision_mask] (legacy)
    - Int: class index (with optional batch_size parameter)
    - None: unconditional generation (with optional batch_size parameter)
    """
    
    def __init__(self, data: Union[Dict, Tuple[Dict, Dict], List, int, None], batch_size: Optional[int] = None):
        self.data = data
        self._batch_size = batch_size  # Can be set explicitly for None and int cases
        self._feature_data = None
        self._padding_masks = None
    
    @property
    def batch_size(self) -> int:
        """Extract batch size from the wrapped data"""
        if self._batch_size is not None:
            return self._batch_size
        
        if self.data is None:
            raise ValueError("Cannot determine batch size from None data. Use FeatureBatch(None, batch_size=B)")
        elif isinstance(self.data, int):
            raise ValueError("Cannot determine batch size from single int (class index). Use FeatureBatch(class_id, batch_size=B)")
        elif isinstance(self.data, list):
            # Legacy format: [text_features, vision_features, text_mask, vision_mask]
            if len(self.data) > 0:
                first_item = self.data[0]
                if hasattr(first_item, 'shape'):
                    self._batch_size = first_item.shape[0]
                else:
                    raise ValueError(f"Cannot determine batch size from list item: {type(first_item)}")
            else:
                raise ValueError("Cannot determine batch size from empty list")
        elif isinstance(self.data, tuple):
            # New flat dict tuple format: (features_dict, masks_dict)
            if len(self.data) == 2:
                features_dict, masks_dict = self.data
                # Find first tensor in features_dict
                for feature_id, tensor in features_dict.items():
                    if hasattr(tensor, 'shape'):
                        self._batch_size = tensor.shape[0]
                        break
                
                if self._batch_size is None:
                    raise ValueError("Cannot determine batch size from tuple data - no tensors found")
            else:
                raise ValueError(f"Expected tuple of length 2 (features, masks), got length {len(self.data)}")
        elif isinstance(self.data, dict):
            # Nested dict format: find first tensor and extract batch size
            for category, features in self.data.items():
                if isinstance(features, dict):
                    for feature_type, feature_info in features.items():
                        if isinstance(feature_info, dict) and 'features' in feature_info:
                            tensor = feature_info['features']
                            if hasattr(tensor, 'shape'):
                                self._batch_size = tensor.shape[0]
                                break
                    if self._batch_size is not None:
                        break
            
            if self._batch_size is None:
                raise ValueError("Cannot determine batch size from dict data - no tensors found")
        else:
            raise ValueError(f"Unsupported data type for batch size extraction: {type(self.data)}")
        
        return self._batch_size
    
    @property
    def is_tuple_format(self) -> bool:
        """Check if data is in flat dict tuple format"""
        return isinstance(self.data, tuple) and len(self.data) == 2
    
    @property
    def is_dict_format(self) -> bool:
        """Check if data is in nested dict format"""
        return isinstance(self.data, dict)
    
    @property
    def is_list_format(self) -> bool:
        """Check if data is in legacy list format"""
        return isinstance(self.data, list)
    
    @property
    def is_class_format(self) -> bool:
        """Check if data is a class index"""
        return isinstance(self.data, int)
    
    @property
    def is_none(self) -> bool:
        """Check if data is None (unconditional)"""
        return self.data is None
    
    @property
    def class_id(self) -> Optional[int]:
        """Get class id if this is a class format"""
        if isinstance(self.data, int):
            return self.data
        return None

    def to(self, device: torch.device, non_blocking: bool = True) -> 'FeatureBatch':
        """Move the FeatureBatch to a specific device"""
        if self.data is not None:
            self.data = move_to_device(self.data, device, non_blocking=non_blocking)
        return self

    def to_feature_mapper_format(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Convert to the flat format expected by PerFeatureMapper.
        Supports both nested dict format and flat tuple format.
        """
        if not (self.is_dict_format or self.is_tuple_format):
            raise ValueError(f"to_feature_mapper_format() only supports dict or tuple format, got {type(self.data)}")
        
        if self._feature_data is None or self._padding_masks is None:
            if self.is_tuple_format:
                # New flat tuple format: (features_dict, masks_dict)  
                features_dict, masks_dict = cast(Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], self.data)
                self._feature_data = features_dict
                self._padding_masks = masks_dict
            else:
                # Legacy nested dict format
                dict_data = cast(Dict[str, Dict[str, Dict[str, torch.Tensor]]], self.data)
                self._feature_data, self._padding_masks = preprocess_label_B_to_feature_mapper_format(dict_data)
        
        return self._feature_data, self._padding_masks
    
    def get_categories(self) -> List[str]:
        """Get list of feature categories"""
        if self.is_tuple_format:
            # Extract categories from flat feature keys like 'txt.bert_cls' -> 'txt'
            features_dict, _ = cast(Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], self.data)
            categories = set()
            for feature_id in features_dict.keys():
                if '.' in feature_id:
                    category = feature_id.split('.')[0]
                    categories.add(category)
            return list(categories)
        elif self.is_dict_format:
            # Type guard: we know it's a dict
            dict_data = cast(Dict[str, Any], self.data)
            return list(dict_data.keys())
        else:
            return []
    
    def get_feature_types(self, category: str) -> List[str]:
        """Get list of feature types for a category"""
        if self.is_tuple_format:
            # Extract feature types from flat feature keys like 'txt.bert_cls' -> 'bert_cls'
            features_dict, _ = cast(Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], self.data)
            feature_types = []
            for feature_id in features_dict.keys():
                if '.' in feature_id:
                    cat, feature_type = feature_id.split('.', 1)
                    if cat == category:
                        feature_types.append(feature_type)
            return feature_types
        elif self.is_dict_format:
            # Type guard: we know it's a dict
            dict_data = cast(Dict[str, Dict[str, Any]], self.data)
            if category not in dict_data:
                return []
            return list(dict_data[category].keys())
        else:
            return []
    
    def __repr__(self):
        if self.is_none:
            batch_info = f", batch_size={self._batch_size}" if self._batch_size is not None else ""
            return f"FeatureBatch(None{batch_info})"
        elif self.is_class_format:
            batch_info = f", batch_size={self._batch_size}" if self._batch_size is not None else ""
            return f"FeatureBatch(class={self.data}{batch_info})"
        elif self.is_tuple_format:
            # New flat tuple format
            features_dict, masks_dict = cast(Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], self.data)
            categories = self.get_categories()
            total_features = len(features_dict)
            return f"FeatureBatch(tuple, categories={categories}, features={total_features}, batch_size={self.batch_size})"
        elif self.is_list_format:
            # Type guard: we know it's a list
            list_data = cast(List[Any], self.data)
            return f"FeatureBatch(list, len={len(list_data)}, batch_size={self.batch_size})"
        elif self.is_dict_format:
            categories = self.get_categories()
            total_features = sum(len(self.get_feature_types(cat)) for cat in categories)
            return f"FeatureBatch(dict, categories={categories}, features={total_features}, batch_size={self.batch_size})"
        else:
            return f"FeatureBatch({type(self.data)})"
    
    @classmethod
    def create_for_inference(cls, label_B: Union[Dict, List, int, None], batch_size: int) -> 'FeatureBatch':
        """
        Convenience factory method for inference scenarios where batch_size is known.
        
        Args:
            label_B: The label data (can be None, int, dict, or list)
            batch_size: Known batch size from inference context
            
        Returns:
            FeatureBatch instance with proper batch_size handling
        """
        if label_B is None or isinstance(label_B, int):
            # For None and int, we need to provide batch_size explicitly
            return cls(label_B, batch_size=batch_size)
        else:
            # For dict and list, batch_size can be inferred
            return cls(label_B)
