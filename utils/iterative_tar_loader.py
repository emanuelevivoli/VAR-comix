#!/usr/bin/env python3
"""
Iterative tar loader - streams data on-demand (good for production)
Adapted from IterativeWebDatasetLoader but simplified for tar-only usage
"""

import webdataset as wds
import os
import json
import io
import numpy as np
from PIL import Image
import torch
from typing import List, Dict, Any, Optional
import logging

from .feature_config import FeatureConfig
from .file_processors import process_png, process_json, process_textual_npz, process_visual_npz

logger = logging.getLogger(__name__)


class IterativeTarLoader:
    """
    Iterative tar loader using WebDataset for streaming
    Good for production with many tar files
    """
    
    def __init__(self, 
                 tar_paths: List[str],
                 feature_config: FeatureConfig,
                 transform=None,
                 shuffle_buffer_size: int = 100,
                 filter_classes: List[str] = None,
                 **kwargs):
        
        self.tar_paths = tar_paths
        self.feature_config = feature_config
        self.feature_specs = feature_config.get_feature_specs()
        self.transform = transform
        self.shuffle_buffer_size = shuffle_buffer_size
        self.filter_classes = filter_classes or ['story', 'first-page']
        
        logger.info(f"IterativeTarLoader initialized:")
        logger.info(f"  Tar files: {len(tar_paths)}")
        logger.info(f"  Requested features: {feature_config.get_requested_features()}")
        logger.info(f"  Shuffle buffer: {shuffle_buffer_size}")
    
    def create_dataset(self) -> wds.WebDataset:
        """Create streaming webdataset pipeline"""
        logger.info("Creating streaming webdataset pipeline...")
        
        # Create webdataset from tar files
        dataset = wds.WebDataset(self.tar_paths, shardshuffle=True)
        
        # Add processing pipeline
        dataset = (dataset
                  .shuffle(self.shuffle_buffer_size)  # Shuffle samples
                  .decode(self._custom_decoder)  # Custom decoder for our file types
                  .map(self._process_sample)  # Process each sample
                  .select(self._filter_sample)  # Filter valid samples
                  )
        
        return dataset
    
    def _custom_decoder(self, key: str, data: bytes) -> Any:
        """Custom decoder for different file types"""
        if key.endswith('.jpg') or key.endswith('.png'):
            return process_png(data, self.transform)
        elif key.endswith('.json'):
            return process_json(data)
        elif key.endswith('.npz'):
            return data  # Keep as bytes for later processing
        else:
            return data
    
    def _process_sample(self, sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single sample from webdataset"""
        try:
            # Extract key components
            key = sample.get("__key__", "unknown")
            
            # Get image
            image = sample.get("jpg") or sample.get("jpeg") or sample.get("png")
            if image is None:
                return None
            
            # Get metadata
            metadata = sample.get("json")
            if metadata is None:
                return None
            
            # Extract features
            features = self._extract_features_from_sample(sample, key)
            
            # Check if we have all required features
            if len(features) != len(self.feature_specs):
                return None
            
            return {
                "key": key,
                "image": image,
                "features": features,
                "metadata": metadata
            }
            
        except Exception as e:
            logger.warning(f"Error processing sample {sample.get('__key__', 'unknown')}: {e}")
            return None
    
    def _extract_features_from_sample(self, sample: Dict[str, Any], key: str) -> Dict[str, torch.Tensor]:
        """Extract features from webdataset sample"""
        features = {}
        
        for feature_id, spec in self.feature_specs.items():
            # Get the expected file key in the tar
            pattern = spec.get_tar_filename_pattern().replace('_', '').replace('.npz', '.npz')  # Remove leading _
            
            # Look for matching key in sample
            matching_key = None
            for sample_key in sample.keys():
                if pattern in sample_key:
                    matching_key = sample_key
                    break
            
            if matching_key and matching_key in sample:
                npz_data = sample[matching_key]
                if isinstance(npz_data, bytes):
                    try:
                        if spec.category == "txt":
                            feature_tensor = process_textual_npz(npz_data, spec)
                        elif spec.category == "img":
                            feature_tensor = process_visual_npz(npz_data, spec)
                        else:
                            continue
                        
                        features[feature_id] = feature_tensor
                        
                    except Exception as e:
                        logger.debug(f"Failed to process {feature_id} for {key}: {e}")
        
        return features
    
    def _filter_sample(self, sample: Optional[Dict[str, Any]]) -> bool:
        """Filter samples based on quality criteria"""
        if sample is None:
            return False
        
        metadata = sample.get("metadata", {})
        
        # BookBERT filtering
        page_class = metadata.get('page_class', '')
        if page_class not in self.filter_classes:
            return False
        
        # Check if we have required features
        features = sample.get("features", {})
        if len(features) != len(self.feature_specs):
            return False
        
        return True
    
    def create_dataloader(self, batch_size: int = 32, num_workers: int = 0) -> torch.utils.data.DataLoader:
        """Create a PyTorch DataLoader from the streaming dataset"""
        dataset = self.create_dataset()
        
        def collate_fn(batch):
            """Custom collate function for streaming samples"""
            if not batch:
                return None, None
            
            # Filter out None samples
            valid_samples = [sample for sample in batch if sample is not None]
            
            if not valid_samples:
                return None, None
            
            batch_size = len(valid_samples)
            
            # Process images
            images = []
            for sample in valid_samples:
                image = sample['image']
                if hasattr(image, 'mode'):  # PIL Image
                    img_array = np.array(image)
                    img_tensor = torch.tensor(img_array).permute(2, 0, 1).float() / 255.0
                    images.append(img_tensor)
                else:
                    images.append(image)
            
            batched_images = torch.stack(images) if images else torch.zeros(batch_size, 3, 256, 256)
            
            # Process features
            batched_features = {}
            
            for feature_id in self.feature_specs.keys():
                feature_tensors = []
                
                for sample in valid_samples:
                    if feature_id in sample['features']:
                        feature_tensor = sample['features'][feature_id]
                        # Ensure tensor has batch dimension
                        if feature_tensor.dim() == 2:  # [seq_len, dim]
                            feature_tensor = feature_tensor.unsqueeze(0)  # [1, seq_len, dim]
                        feature_tensors.append(feature_tensor)
                    else:
                        # Create dummy feature
                        spec = self.feature_specs[feature_id]
                        dummy_tensor = torch.zeros(1, spec.num_tokens, spec.hidden_dim)
                        feature_tensors.append(dummy_tensor)
                
                if feature_tensors:
                    batched_features[feature_id] = torch.cat(feature_tensors, dim=0)
            
            return batched_images, batched_features
        
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            pin_memory=True
        )


def create_iterative_dataloader(
    tar_paths: List[str],
    feature_config: FeatureConfig,
    batch_size: int = 32,
    shuffle_buffer_size: int = 100,
    num_workers: int = 0,
    transform=None,
    **kwargs
) -> torch.utils.data.DataLoader:
    """
    Create an iterative PyTorch DataLoader for tar files using WebDataset
    
    Args:
        tar_paths: List of paths to tar files
        feature_config: FeatureConfig specifying which features to load
        batch_size: Batch size
        shuffle_buffer_size: Size of shuffle buffer for randomization
        num_workers: Number of worker processes
        transform: Image transforms
        
    Returns:
        PyTorch DataLoader with streaming capability
    """
    
    loader = IterativeTarLoader(
        tar_paths=tar_paths,
        feature_config=feature_config,
        transform=transform,
        shuffle_buffer_size=shuffle_buffer_size,
        **kwargs
    )
    
    return loader.create_dataloader(batch_size=batch_size, num_workers=num_workers)
