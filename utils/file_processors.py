#!/usr/bin/env python3
"""
File processors - utility functions for decoding different file types from tar archives
These are used by the dataloader/collator
"""

import io
import os
import csv
import json

import torch
import numpy as np

from PIL import Image
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path

from .feature_config import FeatureSpec



def count_samples_from_csv(csv_path: str,
                           tar_files: List[str] = None,
                           filter_classes: List[str] = None,
                           required_features: List[str] = None) -> Tuple[int, int]:
    """
    Count pages and panels from _info.csv file.
    
    Args:
        csv_path: Path to _info.csv file
        tar_files: List of tar files to include (if None, include all). Can be full paths or just filenames.
        filter_classes: List of page classes to include (e.g., ['story', 'first-page'])
        required_features: List of required feature columns (e.g., ['has_txtcls_bert_npz'])
        
    Returns:
        Tuple of (num_pages, num_panels)
    """
    # Convert tar_files to just basenames if full paths provided
    if tar_files:
        tar_basenames = {os.path.basename(tf) for tf in tar_files}
    else:
        tar_basenames = None
    
    total_pages = 0
    total_panels = 0
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            # Filter by tar file if specified
            if tar_basenames and row['tar_file'] not in tar_basenames:
                continue
            
            # Filter by page class
            page_class = row['page_class']
            if filter_classes and page_class not in filter_classes:
                continue
            
            # Filter by required features
            if required_features:
                has_all_features = all(
                    row.get(feat, 'False') == 'True'
                    for feat in required_features
                )
                if not has_all_features:
                    continue
            
            # Count this page
            total_pages += 1
            
            # Get panel count (use valid_panels if available, otherwise num_panels)
            num_panels = int(row.get('valid_panels', row.get('num_panels', 0)))
            total_panels += num_panels
    
    return total_pages, total_panels



def count_panels_for_training(data_path: str,
                              train_tar_paths: List[str],
                              val_tar_paths: List[str],
                              filter_classes: List[str] = None,
                              required_features: List[str] = None) -> Tuple[int, int]:
    """
    Count panels for training and validation splits.
    
    This function matches the interface expected by train.py.
    
    Args:
        data_path: Path to the data directory (containing _info.csv)
        train_tar_paths: List of tar file paths for training
        val_tar_paths: List of tar file paths for validation
        filter_classes: Page classes to include (default: ['story', 'first-page'])
        required_features: Required features (default: None = all pages)
        
    Returns:
        Tuple of (train_panel_count, val_panel_count)
    """
    # Default filter to match webdataset_pipeline.py
    if filter_classes is None:
        filter_classes = ['story', 'first-page']
    
    # Find _info.csv file
    data_dir = Path(data_path)
    csv_path = data_dir / '_info.csv'
    
    if not csv_path.exists():
        # Try parent directory
        csv_path = data_dir.parent / '_info.csv'
    
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find _info.csv in {data_dir} or {data_dir.parent}. "
            f"Please run generate_info_csv.py first."
        )
    
    # Count train panels
    _, train_panels = count_samples_from_csv(
        csv_path=str(csv_path),
        tar_files=train_tar_paths,
        filter_classes=filter_classes,
        required_features=required_features
    )
    
    # Count val panels
    _, val_panels = count_samples_from_csv(
        csv_path=str(csv_path),
        tar_files=val_tar_paths,
        filter_classes=filter_classes,
        required_features=required_features
    )
    
    return train_panels, val_panels

def process_png(png_data: bytes, transform=None):
    """Process PNG image data - returns PIL Image or transformed tensor"""
    image = Image.open(io.BytesIO(png_data))
    if transform:
        return transform(image)  # Transform may return tensor
    return image  # Return PIL Image for collator to handle


def process_json(json_data: bytes) -> Dict[str, Any]:
    """Process JSON metadata"""
    return json.loads(json_data.decode('utf-8'))


def process_textual_npz(npz_data: bytes, feature_spec: FeatureSpec) -> Tuple[torch.Tensor, int]:
    """
    Process textual NPZ based on feature specification
    Returns tensor ready for the feature mapper and original sequence length
    
    Returns:
        features: torch.Tensor - processed features
        original_length: int - original sequence length before padding
    """
    data = np.load(io.BytesIO(npz_data))
    
    model = feature_spec.model
    granularity = feature_spec.granularity
    
    # Select the right tensor based on config - ACTUAL CURRENT TAR STRUCTURE
    if model == "bert":
        if granularity == "cls":
            # Fixed-length features: [num_panels, dim] - directly from 'features' key
            features = torch.tensor(data['features'], dtype=torch.float32)  # [num_panels, 768]
            original_length = features.shape[0]  # num_panels
                
        elif granularity == "seq":
            # Variable-length sequence features: sentence_0, sentence_1, sentence_2, etc.
            # Get number of panels from num_sentences
            num_panels = int(data['num_sentences'])
            features = []
            original_lengths = []
            
            for panel_idx in range(num_panels):
                sentence_key = f'sentence_{panel_idx}'
                if sentence_key in data:
                    panel_tensor = torch.tensor(data[sentence_key], dtype=torch.float32)  # [num_sentences, dim]
                    original_length = panel_tensor.shape[0]
                    
                    # Pad to max length (25 tokens)
                    max_len = feature_spec.num_tokens  # 25
                    if original_length > max_len:
                        # Truncate if too long
                        panel_tensor = panel_tensor[:max_len]
                        original_length = max_len
                    elif original_length < max_len:
                        # Pad if too short
                        padding = torch.zeros(max_len - original_length, panel_tensor.shape[1], dtype=torch.float32)
                        panel_tensor = torch.cat([panel_tensor, padding], dim=0)
                    
                    features.append(panel_tensor)
                    original_lengths.append(original_length)
                else:
                    # Missing sentence for this panel - create dummy
                    dummy_tensor = torch.zeros(feature_spec.num_tokens, feature_spec.hidden_dim, dtype=torch.float32)
                    features.append(dummy_tensor)
                    original_lengths.append(0)
            
            # Stack all panels: [num_panels, max_len, dim]
            features = torch.stack(features, dim=0)
            original_length = original_lengths  # List of original lengths per panel
             
    elif model == "t5":
        # NEW UNIFIED STRUCTURE: T5 NPZ contains all pooling types as separate keys
        # Extract the specific pooling type based on granularity (e.g., 'mean', 'max', 'cls', etc.)
        if granularity in data:
            features = torch.tensor(data[granularity], dtype=torch.float32)  # [num_panels, 768]
            original_length = features.shape[0]  # num_panels
        else:
            raise ValueError(f"T5 pooling type '{granularity}' not found in NPZ file. Available keys: {list(data.keys())}")
            
    elif model == "clip":
        if granularity == "seq":
            # Variable-length sequence features: sentence_0, sentence_1, sentence_2, etc.
            # Get number of panels from num_sentences  
            num_panels = int(data['num_sentences'])
            features = []
            original_lengths = []
            
            for panel_idx in range(num_panels):
                sentence_key = f'sentence_{panel_idx}'
                if sentence_key in data:
                    panel_tensor = torch.tensor(data[sentence_key], dtype=torch.float32)  # [num_sentences, dim]
                    original_length = panel_tensor.shape[0]
                    
                    # Pad to max length (25 tokens)
                    max_len = feature_spec.num_tokens  # 25
                    if original_length > max_len:
                        # Truncate if too long
                        panel_tensor = panel_tensor[:max_len]
                        original_length = max_len
                    elif original_length < max_len:
                        # Pad if too short
                        padding = torch.zeros(max_len - original_length, panel_tensor.shape[1], dtype=torch.float32)
                        panel_tensor = torch.cat([panel_tensor, padding], dim=0)
                    
                    features.append(panel_tensor)
                    original_lengths.append(original_length)
                else:
                    # Missing sentence for this panel - create dummy
                    dummy_tensor = torch.zeros(feature_spec.num_tokens, feature_spec.hidden_dim, dtype=torch.float32)
                    features.append(dummy_tensor)
                    original_lengths.append(0)
            
            # Stack all panels: [num_panels, max_len, dim]
            features = torch.stack(features, dim=0)
            original_length = original_lengths  # List of original lengths per panel
                
    else:
        raise ValueError(f"Unsupported textual config: {model}_{granularity}")
    
    return features, original_length


def process_visual_npz(npz_data: bytes, feature_spec: FeatureSpec) -> Tuple[torch.Tensor, int]:
    """
    Process visual NPZ based on feature specification
    Returns tensor ready for the feature mapper and original sequence length
    
    Returns:
        features: torch.Tensor - processed features
        original_length: int - original sequence length (always 1 for visual)
    """
    data = np.load(io.BytesIO(npz_data))
    
    model = feature_spec.model
    granularity = feature_spec.granularity
    
    # Select the right tensor based on config - NEW UNIFIED STRUCTURE
    if model == 'clip':
        if granularity == "hidden":
            # New structure: CLIP NPZ contains 'hidden' key directly - ALREADY per-panel!
            features = torch.tensor(data['hidden'], dtype=torch.float32)  # [num_panels, 1280]
            original_length = features.shape[0]  # Number of panels
        elif granularity == "projection": 
            # New structure: CLIP NPZ contains 'projection' key directly - ALREADY per-panel!
            features = torch.tensor(data['projection'], dtype=torch.float32)  # [num_panels, 1024]
            original_length = features.shape[0]  # Number of panels
            
    elif model == 'dino':
        if granularity == "hidden":
            # New structure: DINO NPZ contains 'hidden' key directly - ALREADY per-panel!
            features = torch.tensor(data['hidden'], dtype=torch.float32)  # [num_panels, 768]
            original_length = features.shape[0]  # Number of panels
    else:
        raise ValueError(f"Unsupported visual config: {model}_{granularity}")
        
    return features, original_length


def create_padding_mask(features: torch.Tensor) -> torch.Tensor:
    """Create padding mask for features tensor"""
    if features.dim() == 3:  # [batch, seq_len, dim]
        return torch.ones(features.shape[0], features.shape[1])
    elif features.dim() == 2:  # [seq_len, dim]
        return torch.ones(1, features.shape[0])
    else:
        return torch.ones(1, 1)