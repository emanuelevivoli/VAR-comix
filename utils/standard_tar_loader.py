#!/usr/bin/env python3
"""
Standard tar loader - loads everything into memory (good for debugging)
Adapted from WebDatasetComicLoader but simplified for tar-only usage
"""

import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Optional
import logging

from .feature_config import FeatureConfig
from .unified_collator import UnifiedTarCollator

logger = logging.getLogger(__name__)


class StandardTarDataset(Dataset):
    """
    Standard dataset that loads all tar data into memory
    Good for debugging with small number of tar files
    """
    
    def __init__(self, 
                 tar_paths: List[str],
                 feature_config: FeatureConfig,
                 transform=None,
                 filter_classes: List[str] = None,
                 max_pages_per_tar: int = None):
        
        self.tar_paths = tar_paths
        self.feature_config = feature_config
        self.transform = transform
        self.filter_classes = filter_classes or ['story', 'first-page']
        self.max_pages_per_tar = max_pages_per_tar
        
        # Create collator for processing
        self.collator = UnifiedTarCollator(feature_config, transform, filter_classes)
        
        # Load all data into memory
        print(f"📁 Loading {len(tar_paths)} tar files in STANDARD mode...")
        self.data = self.collator.process_tar_files(tar_paths, max_pages_per_tar)
        print(f"✅ Loaded {len(self.data)} valid pages")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def create_standard_dataloader(
    tar_paths: List[str],
    feature_config: FeatureConfig,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    transform=None,
    max_pages_per_tar: int = None,
    **kwargs
) -> DataLoader:
    """
    Create a standard PyTorch DataLoader for tar files
    
    Args:
        tar_paths: List of paths to tar files
        feature_config: FeatureConfig specifying which features to load
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        transform: Image transforms
        max_pages_per_tar: Max pages to load per tar (for debugging)
        
    Returns:
        PyTorch DataLoader
    """
    
    # Create dataset
    dataset = StandardTarDataset(
        tar_paths=tar_paths,
        feature_config=feature_config,
        transform=transform,
        max_pages_per_tar=max_pages_per_tar
    )
    
    # The dataset already returns processed panel samples, so we just need to batch them
    # Use the dataset's collator for batching
    def collate_fn(batch):
        """Collate function that batches already processed panel samples"""
        return dataset.collator.collate_batch(batch)
    
    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        **kwargs
    )
    
    return dataloader


def collect_tar_files_from_group(group_path: str, max_tar_files: int = None, 
                                tar_pattern: str = "*.tar",
                                shuffle_tars: bool = True) -> List[str]:
    """
    Collect tar files from a specific group directory (e.g., group_00_sort)
    
    Args:
        group_path: Path to the group directory
        max_tar_files: Maximum number of tar files to collect (None for all)
        tar_pattern: Pattern to match tar files
        shuffle_tars: Whether to shuffle the tar file list before selecting
    
    Returns:
        List of tar file paths
    """
    import random
    
    if not os.path.exists(group_path):
        raise FileNotFoundError(f"Group directory not found at {group_path}")
    
    # Find all tar files matching the pattern
    tar_pattern_full = os.path.join(group_path, tar_pattern)
    tar_paths = glob.glob(tar_pattern_full)
    
    if not tar_paths:
        raise FileNotFoundError(f"No tar files found matching pattern: {tar_pattern_full}")
    
    # Sort for reproducibility
    tar_paths.sort()
    
    # Shuffle if requested
    if shuffle_tars:
        random.shuffle(tar_paths)
    
    # Limit number of files
    if max_tar_files is not None and max_tar_files > 0:
        tar_paths = tar_paths[:max_tar_files]
    
    logger.info(f"Found {len(tar_paths)} tar files in {group_path} (max_tar_files={max_tar_files})")
    logger.info(f"Sample tar files: {[os.path.basename(p) for p in tar_paths[:5]]}")
    
    return tar_paths
