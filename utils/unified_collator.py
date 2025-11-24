#!/usr/bin/env python3
"""
Unified collator that handles all file types and creates batches ready for the feature mapper
This replaces the complex dataset processing logic
"""

import os
import tarfile
import torch
import numpy as np
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import logging

from .feature_config import FeatureConfig
from .file_processors import process_png, process_json, process_textual_npz, process_visual_npz, create_padding_mask
from .padding_manager import PaddingManager

logger = logging.getLogger(__name__)


class UnifiedTarCollator:
    """
    Unified collator that processes tar files and creates batches ready for feature mapper
    This handles the file processing logic that was previously in the dataset
    """
    
    def __init__(self, 
                 feature_config: FeatureConfig,
                 transform=None,
                 filter_classes: List[str] = None):
        
        self.feature_config = feature_config
        self.feature_specs = feature_config.get_feature_specs()
        self.transform = transform
        self.filter_classes = filter_classes or ['story', 'first-page']
        
        # Initialize padding manager
        self.padding_manager = PaddingManager(feature_config)
        
        print(f"🔧 UnifiedTarCollator initialized with {len(self.feature_specs)} feature types")
        for feature_id, spec in self.feature_specs.items():
            print(f"  - {feature_id}: {spec.hidden_dim}D -> {spec.num_tokens} tokens")
    
    def process_tar_files(self, tar_paths: List[str], max_pages_per_tar: int = None) -> List[Dict[str, Any]]:
        """
        Process tar files and return list of valid page samples
        This replaces the TarDataset._load_standard() method
        """
        all_samples = []
        
        for tar_idx, tar_path in enumerate(tar_paths):
            print(f"📦 Processing tar {tar_idx+1}/{len(tar_paths)}: {os.path.basename(tar_path)}")
            
            try:
                with tarfile.open(tar_path, 'r') as tar:
                    # Group files by page
                    page_files = defaultdict(dict)
                    for member in tar.getmembers():
                        if member.isfile():
                            page_key = self._extract_page_key(member.name)
                            if page_key:
                                file_type = self._get_file_type(member.name)
                                # Use filename as key instead of file_type to avoid overwriting
                                page_files[page_key][member.name] = member
                    
                    print(f"  Found {len(page_files)} pages in tar")
                    
                    # Process each page
                    valid_pages = 0
                    processed_pages = 0
                    
                    for page_key, files in page_files.items():
                        if max_pages_per_tar and processed_pages >= max_pages_per_tar:
                            break
                            
                        try:
                            panel_samples = self._process_page_files(tar, files, page_key)
                            if panel_samples:
                                all_samples.extend(panel_samples)  # Add all panels from this page
                                valid_pages += 1
                            processed_pages += 1
                        except Exception as e:
                            logger.debug(f"Failed to process page {page_key}: {e}")
                    
                    print(f"  ✅ {valid_pages} pages processed -> {len(all_samples)} panels created")
                    
            except Exception as e:
                logger.error(f"Failed to process tar {tar_path}: {e}")
                continue
                
        print(f"🎯 Total panels extracted: {len(all_samples)}")
        return all_samples
    
    def _extract_page_key(self, filename: str) -> Optional[str]:
        """Extract page key from filename (e.g., 'c00004_p013.jpg' -> 'c00004_p013')"""
        basename = os.path.basename(filename)
        
        # Handle different file patterns
        if '_segmentation.npz' in basename:
            # c00004_p013_segmentation.npz -> c00004_p013
            return basename.replace('_segmentation.npz', '')
        elif '_txtcls.' in basename or '_txtseq.' in basename or '_imgcls.' in basename:
            # c00004_p013_txtcls.bert.npz -> c00004_p013
            parts = basename.split('_')
            if len(parts) >= 2:
                return '_'.join(parts[:2])  # c00004_p013
        else:
            # c00004_p013.jpg, c00004_p013.json -> c00004_p013
            return basename.split('.')[0]
        
        return None
    
    def _get_file_type(self, filename: str) -> str:
        """Get file type from filename"""
        if filename.endswith('.jpg') or filename.endswith('.png'):
            return 'png'
        elif filename.endswith('.json'):
            return 'json'
        elif '.npz' in filename:
            return 'npz'
        else:
            return 'other'
    
    def _process_page_files(self, tar: tarfile.TarFile, files: Dict, page_key: str) -> Optional[List[Dict]]:
        """Process all files for a single page and return individual panels"""
        # Find JSON file
        json_file = None
        for filename, member in files.items():
            if filename.endswith('.json'):
                json_file = member
                break
                
        if not json_file:
            return None
            
        # Load metadata first
        json_data = tar.extractfile(json_file).read()
        metadata = process_json(json_data)
        
        # Filter by page class
        page_class = metadata.get('page_class', '')
        if page_class not in self.filter_classes:
            return None
            
        # Process full page image (don't transform yet)
        full_page_image = None
        for filename, member in files.items():
            if filename.endswith('.jpg') or filename.endswith('.png'):
                png_data = tar.extractfile(member).read()
                full_page_image = process_png(png_data, transform=None)  # Don't transform yet
                break
        
        if full_page_image is None:
            return None
        
        # Extract individual panels from the page
        panels = metadata.get('panels', [])
        if not panels:
            return None
        
        panel_samples = []
        for panel_idx, panel_info in enumerate(panels):
            panel_image, original_panel_size = self._extract_panel_from_page(full_page_image, panel_info)
            if panel_image is not None:
                # Apply transform to panel image
                if self.transform:
                    panel_image = self.transform(panel_image)
                
                # Process features for this specific panel
                panel_features, panel_feature_lengths = self._process_panel_features(
                    files, panel_idx, len(panels), tar
                )
                
                # Skip panel if missing required features
                if len(panel_features) != len(self.feature_specs):
                    continue
                
                panel_sample = {
                    'page_key': page_key,
                    'panel_idx': panel_idx,
                    'panel_key': f"{page_key}_panel_{panel_idx}",
                    'image': panel_image,
                    'features': panel_features,  # Features are per-panel
                    'feature_lengths': panel_feature_lengths,
                    'metadata': metadata,
                    'panel_info': panel_info,
                    'original_panel_size': original_panel_size  # Preserve original size
                }
                panel_samples.append(panel_sample)
        
        return panel_samples if panel_samples else None
    
    def _extract_panel_from_page(self, page_image: Image.Image, panel_info: Dict) -> Optional[tuple]:
        """Extract individual panel from full page using bounding box"""
        try:
            bbox = panel_info.get('bbox')
            if not bbox or len(bbox) != 4:
                return None
            
            x1, y1, x2, y2 = bbox
            page_width, page_height = page_image.size
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(page_width - 1, int(x1)))
            y1 = max(0, min(page_height - 1, int(y1)))
            x2 = max(x1 + 1, min(page_width, int(x2)))
            y2 = max(y1 + 1, min(page_height, int(y2)))
            
            # Crop the panel from the full page
            panel_image = page_image.crop((x1, y1, x2, y2))
            original_size = panel_image.size  # Store original panel size
            
            # Resize panel to consistent size for batching
            target_size = (256, 256)
            panel_image = panel_image.resize(target_size, Image.LANCZOS)
            
            return panel_image, original_size
            
        except Exception as e:
            logger.debug(f"Failed to extract panel: {e}")
            return None
    
    def _process_panel_features(self, files: Dict, panel_idx: int, total_panels: int, tar: tarfile.TarFile) -> tuple:
        """Process features for a specific panel"""
        from .file_processors import process_textual_npz, process_visual_npz
        
        panel_features = {}
        panel_feature_lengths = {}
        
        for feature_id, spec in self.feature_specs.items():
            pattern = spec.get_tar_filename_pattern()
            
            # Find matching file
            matching_file = None
            for filename, member in files.items():
                if pattern in filename:
                    matching_file = member
                    break
                    
            if matching_file:
                try:
                    npz_data = tar.extractfile(matching_file).read()
                    
                    if spec.category == "txt":
                        # Process all panels at once, then extract specific panel
                        features, original_length = process_textual_npz(npz_data, spec)
                        
                        if spec.granularity == "seq":
                            # Sequence features: [num_panels, max_len, dim] -> extract panel
                            panel_features[feature_id] = features[panel_idx]  # [max_len, dim]
                            # original_length is list of lengths per panel
                            panel_feature_lengths[feature_id] = original_length[panel_idx] if isinstance(original_length, list) else original_length
                        else:
                            # Fixed-length features: [num_panels, dim] -> extract panel
                            panel_features[feature_id] = features[panel_idx:panel_idx+1]  # [1, dim]  
                            panel_feature_lengths[feature_id] = 1
                            
                    elif spec.category == "img":
                        # Process visual features
                        features, original_length = process_visual_npz(npz_data, spec)
                        
                        if original_length == 1:
                            # Per-page visual feature: [1, dim] -> replicate for this panel
                            panel_features[feature_id] = features  # [1, dim] - same for all panels
                            panel_feature_lengths[feature_id] = 1
                        else:
                            # Per-panel visual features: [num_panels, dim] -> extract panel
                            panel_features[feature_id] = features[panel_idx:panel_idx+1]  # [1, dim]
                            panel_feature_lengths[feature_id] = 1
                    else:
                        continue
                    
                except Exception as e:
                    logger.debug(f"Failed to process {feature_id} for panel {panel_idx}: {e}")
                    # Don't add to panel_features, causing this panel to be skipped
        
        return panel_features, panel_feature_lengths
    
    def _has_required_features(self, files: Dict[str, Any]) -> bool:
        """
        Check if a page has all required feature files
        Similar to the webdataset pipeline's _has_required_features method
        """
        filenames = set(files.keys())
        
        for feature_id, spec in self.feature_specs.items():
            required_file = self._get_expected_npz_filename(feature_id, spec)
            
            # Check if any file matches the required pattern
            found = False
            for filename in filenames:
                if required_file in filename:
                    found = True
                    break
                    
            if not found:
                logger.debug(f"Missing required feature file for {feature_id}: looking for {required_file}")
                return False
                
        return True
    
    def _get_expected_npz_filename(self, feature_id: str, spec) -> str:
        """
        Map feature ID to expected NPZ filename pattern
        E.g., txt.bert_cls -> txtcls.bert.npz
        """
        if spec.category == "txt":
            if spec.type == "bert":
                if spec.granularity == "cls":
                    return "txtcls.bert.npz"
                elif spec.granularity == "seq":
                    return "txtseq.bert.npz"
            elif spec.type == "t5":
                if spec.granularity == "cls" or spec.granularity == "mean":
                    return "txtcls.t5.npz"
                elif spec.granularity == "seq":
                    return "txtseq.t5.npz"
            elif spec.type == "clip":
                if spec.granularity == "seq":
                    return "txtseq.clip.npz"
        elif spec.category == "img":
            if spec.type == "clip":
                if spec.granularity == "cls" or spec.granularity == "hidden":
                    return "imgcls.clip.npz"
            elif spec.type == "dino":
                if spec.granularity == "cls" or spec.granularity == "hidden":
                    return "imgcls.dino.npz"
        
        # Fallback - construct from parts
        granularity_map = {"cls": "cls", "seq": "seq", "mean": "cls", "hidden": "cls"}
        granularity = granularity_map.get(spec.granularity, spec.granularity)
        return f"{spec.category}{granularity}.{spec.type}.npz"
    
    def collate_batch(self, batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Collate a batch of page samples into tensors ready for feature mapper
        Handles proper padding for sequence features
        
        Args:
            batch: List of page samples from process_tar_files()
            
        Returns:
            images: [B, C, H, W] tensor of images
            features: Dict of {feature_id: padded_tensor} ready for feature mapper
        """
        if not batch:
            raise ValueError("Empty batch")
        
        batch_size = len(batch)
        
        # Process images - ensure consistent size
        images = []
        target_size = (256, 256)  # Standard size for batching
        
        for sample in batch:
            image = sample['image']
            if image is not None:
                # Check if it's a tensor or PIL Image
                if torch.is_tensor(image):
                    # Already a tensor - resize if needed
                    if image.shape[-2:] != target_size:
                        image = torch.nn.functional.interpolate(
                            image.unsqueeze(0), size=target_size, mode='bilinear', align_corners=False
                        ).squeeze(0)
                    images.append(image)
                else:
                    # PIL Image - convert to tensor
                    from PIL import Image
                    if isinstance(image, Image.Image):
                        image = image.resize(target_size, Image.LANCZOS)
                    # Use torch.tensor directly to avoid numpy compatibility issues
                    img_array = np.array(image)
                    img_tensor = torch.tensor(img_array, dtype=torch.float32).permute(2, 0, 1) / 255.0
                    images.append(img_tensor)
            else:
                # Create dummy image with target size
                images.append(torch.zeros(3, *target_size))
        
        if images:
            batched_images = torch.stack(images)
        else:
            batched_images = torch.zeros(batch_size, 3, *target_size)
        
        # Process features and collect original lengths
        batched_features = {}
        original_lengths = {}
        
        for feature_id in self.feature_specs.keys():
            feature_tensors = []
            lengths = []
            
            for sample in batch:
                if feature_id in sample['features']:
                    feature_tensor = sample['features'][feature_id]
                    
                    # Handle different tensor dimensions
                    if feature_tensor.dim() == 1:  # [dim] - single feature vector
                        feature_tensor = feature_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, dim]
                    elif feature_tensor.dim() == 2:  # [seq_len, dim] - sequence feature
                        feature_tensor = feature_tensor.unsqueeze(0)  # [1, seq_len, dim]
                    elif feature_tensor.dim() == 3:  # [1, seq_len, dim] - already batched
                        pass  # Keep as is
                    else:
                        logger.warning(f"Unexpected tensor dimension for {feature_id}: {feature_tensor.shape}")
                        continue
                    
                    # Apply padding if needed for sequence features
                    spec = self.feature_specs[feature_id]
                    if spec.granularity == "seq" and feature_tensor.shape[1] < spec.num_tokens:
                        # Pad sequence to max length
                        current_len = feature_tensor.shape[1]
                        padding_len = spec.num_tokens - current_len
                        padding = torch.zeros(1, padding_len, feature_tensor.shape[2], 
                                            dtype=feature_tensor.dtype, device=feature_tensor.device)
                        feature_tensor = torch.cat([feature_tensor, padding], dim=1)
                    elif spec.granularity == "seq" and feature_tensor.shape[1] > spec.num_tokens:
                        # Truncate if too long
                        feature_tensor = feature_tensor[:, :spec.num_tokens, :]
                    
                    feature_tensors.append(feature_tensor)
                    
                    # Get original length
                    if 'feature_lengths' in sample and feature_id in sample['feature_lengths']:
                        lengths.append(sample['feature_lengths'][feature_id])
                    else:
                        # Calculate original length based on non-zero tokens for sequence features
                        if spec.granularity == "seq":
                            # Count non-zero tokens by checking if any dimension is non-zero
                            non_zero_mask = (feature_tensor.squeeze(0).abs().sum(dim=-1) > 1e-8)
                            original_len = non_zero_mask.sum().item()
                            lengths.append(original_len)
                        else:
                            lengths.append(1)  # Fixed-length features have length 1
                else:
                    # Create dummy feature
                    spec = self.feature_specs[feature_id]
                    if spec.granularity == "seq":
                        dummy_tensor = torch.zeros(1, spec.num_tokens, spec.hidden_dim)
                        lengths.append(0)  # No real content
                    else:
                        dummy_tensor = torch.zeros(1, 1, spec.hidden_dim)
                        lengths.append(1)
                    feature_tensors.append(dummy_tensor)
            
            if feature_tensors:
                # Stack along batch dimension
                batched_features[feature_id] = torch.cat(feature_tensors, dim=0)  # [B, seq_len, dim]
                original_lengths[feature_id] = torch.tensor(lengths)  # [B]
        
        # Apply padding to make all sequences consistent length
        padded_features = self.padding_manager.pad_feature_batch(batched_features)
        
        # Create padding masks from original lengths
        padding_masks = {}
        for feature_id, lengths_tensor in original_lengths.items():
            # Get the padded sequence length
            if feature_id in padded_features:
                padded_seq_len = padded_features[feature_id].shape[1]  # [B, seq_len, dim]
                batch_size = padded_features[feature_id].shape[0]
                
                # Create mask: True for valid tokens, False for padding
                mask = torch.zeros(batch_size, padded_seq_len, dtype=torch.bool)
                for i, length in enumerate(lengths_tensor):
                    if length > 0:
                        mask[i, :length] = True
                padding_masks[feature_id] = mask
        
        return batched_images, padded_features, padding_masks


def tar_collate_fn(feature_config: FeatureConfig, transform=None):
    """
    Factory function to create a collate function for PyTorch DataLoader
    
    Usage:
        collate_fn = tar_collate_fn(feature_config)
        dataloader = DataLoader(dataset, collate_fn=collate_fn)
    """
    collator = UnifiedTarCollator(feature_config, transform)
    
    def collate_fn(batch):
        """Collate function that processes raw tar data into model-ready tensors"""
        return collator.collate_batch(batch)
    
    return collate_fn
