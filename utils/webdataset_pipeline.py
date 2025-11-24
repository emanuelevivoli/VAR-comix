#!/usr/bin/env python3
"""
WebDataset Pipeline - efficient

This uses WebDataset to create a clean pipeline that:
1. Automatically groups files by page key (png, json, txtcls.*, txtseq.*, imgcls.*)
2. Filters features we don't need
3. Applies transformations (PIL, tensors, padding, normalization)
4. Keeps features separated (no merging - that's for the model)
5. Extracts individual panels from pages
6. Yields (image, features_dict) ready for model
"""

import webdataset as wds
import torch
import numpy as np
from PIL import Image, ImageFile
# Allow loading of truncated images (e.g. missing EOI marker)
ImageFile.LOAD_TRUNCATED_IMAGES = True
import io
import json
import time
from typing import Dict, List, Any, Optional, Tuple
from typing import Dict, List, Any, Optional, Tuple, Callable
import logging
import tarfile
from webdataset.tariterators import group_by_keys

from utils.feature_config import FeatureConfig
from utils.file_processors import process_json, process_textual_npz, process_visual_npz
from utils.unified_collator import UnifiedTarCollator

logger = logging.getLogger(__name__)

class WebDatasetPipeline:
    """
    WebDataset-based pipeline that:
    - Groups files automatically by page key
    - Filters unwanted features
    - Applies transformations on-the-fly
    - Extracts panels individually
    - Keeps features separated for model
    """
    
    def __init__(self, 
                 feature_config: FeatureConfig,
                 image_transform: Optional[Callable] = None,
                 filter_classes: List[str] = None,
                 shuffle_buffer_size: int = 100):
        
        self.feature_config = feature_config
        self.feature_specs = feature_config.get_feature_specs()
        self.image_transform = image_transform
        self.filter_classes = filter_classes or ['story', 'first-page']
        self.shuffle_buffer_size = shuffle_buffer_size
        
        # Progress tracking
        self.pages_processed = 0
        self.panels_extracted = 0
        self.start_time = None
        
        # Performance tracking
        self.last_log_time = None
        self.last_panels_count = 0
        self.processing_times = []  # Store individual panel processing times
        
        logger.info(f"WebDatasetPipeline initialized:")
        logger.info(f"  Requested features: {list(self.feature_specs.keys())}")
        logger.info(f"  Filter classes: {self.filter_classes}")
        logger.info(f"  Shuffle buffer: {shuffle_buffer_size}")
    
    def create_dataset(self, tar_paths: List[str]) -> wds.WebDataset:
        """
        Create the WebDataset pipeline
        
        The magic of WebDataset:
        - Automatically groups files by key (c00004_p013.jpg, c00004_p013.json, etc.)
        - Streams through tar files efficiently
        - Applies transformations in pipeline
        """
        
        # Convert paths to WebDataset format
        tar_urls = [f"file:{path}" for path in tar_paths]
        
        # Reset progress tracking
        self.pages_processed = 0
        self.panels_extracted = 0
        self.start_time = time.time()
        self.last_log_time = time.time()
        self.last_panels_count = 0
        self.processing_times = []
        
        dataset = (
            wds.WebDataset(tar_urls, shardshuffle=True, empty_check=False)  # Fix shardshuffle warning and empty check
            .shuffle(self.shuffle_buffer_size)  # Shuffle samples
            .decode()  # Auto-decode files (jpg->PIL, json->dict, etc.)
            .map(self._convert_jpg_to_pil)  # Ensure JPG is PIL Image
            .map(self._log_sample_keys)  # Debug: log what we get
            .select(self._filter_valid_pages)  # Filter by page class
            .map(self._process_page_features)  # Process features
            .select(self._has_required_features)  # Only keep pages with all features
            .map(self._extract_all_panels_with_progress)  # Extract ALL panels with progress
            .compose(self._flatten_panel_lists)  # Custom flatten using compose
            # .unbatched()  # Flatten list of panels into individual samples
            # .select(lambda x: x is not None)  # Remove None samples
        )
        
        return dataset
    
    def _flatten_panel_lists(self, source):
        """Flatten lists of panels into individual panel samples"""
        for panel_list in source:
            if isinstance(panel_list, list):
                for panel in panel_list:
                    if panel is not None:
                        yield panel
            elif panel_list is not None:
                # Single panel (not a list)
                yield panel_list
    
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary"""
        if not self.start_time or self.panels_extracted == 0:
            return {}
        
        total_elapsed = time.time() - self.start_time
        avg_processing_time = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0
        
        return {
            'total_panels': self.panels_extracted,
            'total_pages': self.pages_processed,
            'total_time_sec': total_elapsed,
            'panels_per_sec': self.panels_extracted / total_elapsed,
            'pages_per_sec': self.pages_processed / total_elapsed,
            'ms_per_panel': avg_processing_time * 1000,
            'ms_per_1k_panels': avg_processing_time * 1000 * 1000,
            'success_rate': (self.panels_extracted / self.pages_processed * 100) if self.pages_processed > 0 else 0
        }
    
    def log_final_performance(self):
        """Log final performance summary"""
        stats = self.get_performance_summary()
        if not stats:
            return
        
        logger.info(f"🏁 Final Performance Summary:")
        logger.info(f"   Total Processed: {stats['total_panels']} panels from {stats['total_pages']} pages")
        logger.info(f"   Success Rate: {stats['success_rate']:.1f}% (panels extracted vs pages processed)")
        logger.info(f"   Total Time: {stats['total_time_sec']:.1f} seconds")
        logger.info(f"   Average Speed: {stats['panels_per_sec']:.1f} p/s, {stats['pages_per_sec']:.1f} pages/s")
        logger.info(f"   Processing Time: {stats['ms_per_panel']:.2f} ms/panel, {stats['ms_per_1k_panels']:.0f} ms/1k panels")
    
    def _convert_jpg_to_pil(self, sample: Dict) -> Dict:
        """Convert JPG bytes to PIL Image if needed"""
        if 'jpg' in sample:
            try:
                jpg_data = sample['jpg']
                if isinstance(jpg_data, bytes):
                    # Convert bytes to PIL Image
                    sample['jpg'] = Image.open(io.BytesIO(jpg_data)).convert('RGB')
                    # logger.info(f"Converted JPG bytes to PIL Image: {sample['jpg'].size}")
                elif hasattr(jpg_data, 'size'):
                    # Already PIL Image
                    sample['jpg'] = jpg_data.convert('RGB')
                    logger.info(f"JPG already PIL Image: {sample['jpg'].size}")
                else:
                    logger.info(f"Unknown JPG type: {type(jpg_data)}")
                
                # # Set 'image' key for downstream compatibility
                sample['image'] = sample['jpg']
                
            except Exception as e:
                logger.warning(f"Error converting JPG to PIL: {e}. Skipping sample.")
                # Return empty dict to filter out this sample
                return {}
        return sample
    
    def _log_sample_keys(self, sample: Dict) -> Dict:
        """Debug: log what keys we get from WebDataset"""
        # log every sample
        logger.info(f"Sample {self.pages_processed} keys: {list(sample.keys())}")
        return sample
    
    def _filter_valid_pages(self, sample: Dict) -> bool:
        """Filter pages by class (story, first-page, etc.)"""
        try:
            if 'json' not in sample:
                if self.pages_processed % 100 == 0:  # Log every 100th rejection
                    logger.info(f"Rejecting sample - no JSON. Keys: {list(sample.keys())}")
                return False
            
            metadata = sample['json']
            page_class = metadata.get('page_class', '')
            
            is_valid = page_class in self.filter_classes
            
            if not is_valid and self.pages_processed % 100 == 0:
                logger.info(f"Rejecting page class '{page_class}' (not in {self.filter_classes})")
            elif is_valid and self.pages_processed % 50 == 0:
                logger.info(f"Processing page {sample.get('__key__')} (class: {page_class})")
            
            return is_valid
            
        except Exception as e:
            logger.info(f"Error filtering page: {e}")
            return False
    
    def _process_page_features(self, sample: Dict) -> Dict:
        """
        Process all features for a page
        
        WebDataset automatically groups files by key:
        - sample['jpg'] = PIL Image
        - sample['json'] = dict
        - sample['txtcls.bert.npz'] = bytes (need to load as NPZ)
        - sample['txtseq.bert.npz'] = bytes (need to load as NPZ)
        - sample['imgcls.clip.npz'] = bytes (need to load as NPZ)
        - etc.
        """
        try:
            # Start with the original sample
            processed = sample.copy()
            
            # Process each requested feature
            processed['features'] = {}
            processed['feature_lengths'] = {}
            
            for feature_id, spec in self.feature_specs.items():
                feature_key = self._get_feature_key(spec)
                
                if feature_key in sample:
                    try:
                        # WebDataset's .decode() already converts NPZ to dict for us!
                        npz_data = sample[feature_key]
                        
                        # Process the feature based on type
                        if spec.category == "txt":
                            features, lengths = self._process_textual_data(npz_data, spec)
                        elif spec.category == "img":
                            features, lengths = self._process_visual_data(npz_data, spec)
                        else:
                            continue
                        
                        processed['features'][feature_id] = features
                        processed['feature_lengths'][feature_id] = lengths
                        
                    except Exception as e:
                        logger.info(f"Error processing {feature_id} from {feature_key}: {e}")
                else:
                    if self.pages_processed % 50 == 0:
                        logger.info(f"Feature key '{feature_key}' not found for {feature_id}")
            
            return processed
            
        except Exception as e:
            logger.info(f"Error processing page features: {e}")
            return sample
    
    def _get_feature_key(self, spec) -> str:
        """
        Convert feature spec to WebDataset key
        
        WebDataset automatically converts:
        - c00004_p013_txtcls.bert.npz -> 'txtcls.bert.npz'
        - c00004_p013_imgcls.clip.npz -> 'imgcls.clip.npz'
        """
        if spec.category == "txt":
            if spec.granularity == "cls":
                return f"txtcls.{spec.model}.npz"
            elif spec.granularity in ["seq", "sentences"]:
                return f"txtseq.{spec.model}.npz"
            else:
                return f"txtcls.{spec.model}.npz"  # Default to cls
        elif spec.category == "img":
            return f"imgcls.{spec.model}.npz"
        else:
            return f"{spec.category}.{spec.model}.npz"
    
    def _has_required_features(self, sample: Dict) -> bool:
        """Check if sample has all required features"""
        # We need to check if the keys exist in the sample
        # The keys are the feature IDs (e.g., 'txt.bert_cls')
        
        # Also check if image exists (it should be there if _filter_valid_pages passed)
        if 'jpg' not in sample or 'image' not in sample:
            return False
            
        for k, v in self.feature_config.feature_specs.items():
            feature_id = v.get_tar_filename_pattern().replace('_', '')
            if feature_id not in sample:
                return False
        
        return True
    
    def _extract_all_panels_with_progress(self, sample: Dict) -> List[Dict]:
        """Extract ALL panels with progress tracking and detailed performance metrics"""
        panel_start_time = time.time()
        
        all_panels = self._extract_panels(sample)
        
        panel_end_time = time.time()
        panel_processing_time = panel_end_time - panel_start_time
        
        # Update progress
        self.pages_processed += 1
        panels_extracted_this_page = len(all_panels)
        self.panels_extracted += panels_extracted_this_page
        
        if panels_extracted_this_page > 0:
            self.processing_times.append(panel_processing_time / panels_extracted_this_page)  # Per-panel time
        
        # Enhanced logging every 10 panels
        if self.panels_extracted > 0 and self.panels_extracted % 10 == 0:
            current_time = time.time()
            total_elapsed = current_time - self.start_time
            
            # Overall metrics
            overall_pages_per_sec = self.pages_processed / total_elapsed if total_elapsed > 0 else 0
            overall_panels_per_sec = self.panels_extracted / total_elapsed if total_elapsed > 0 else 0
            
            # Recent performance (since last log)
            time_since_last_log = current_time - self.last_log_time if self.last_log_time else total_elapsed
            panels_since_last_log = self.panels_extracted - self.last_panels_count
            recent_panels_per_sec = panels_since_last_log / time_since_last_log if time_since_last_log > 0 else 0
            
            # Calculate ms/1k panels
            avg_processing_time = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0
            ms_per_panel = avg_processing_time * 1000
            ms_per_1k_panels = ms_per_panel * 1000
            
            logger.info(f"📊 Performance Metrics:")
            logger.info(f"   Progress: {self.panels_extracted} panels from {self.pages_processed} pages")
            logger.info(f"   Overall Speed: {overall_panels_per_sec:.1f} p/s ({overall_pages_per_sec:.1f} pages/s)")
            logger.info(f"   Recent Speed: {recent_panels_per_sec:.1f} p/s (last {panels_since_last_log} panels)")
            logger.info(f"   Processing Time: {ms_per_panel:.2f} ms/panel, {ms_per_1k_panels:.0f} ms/1k panels")
            
            # Update for next interval
            self.last_log_time = current_time
            self.last_panels_count = self.panels_extracted
        
        return all_panels

    def _extract_panels(self, sample: Dict) -> List[Dict]:
        """
        Extract ALL individual panels from a page
        
        This converts one page sample into multiple panel samples
        """
        try:
            metadata = sample['json']
            full_page_image = sample['jpg']  # PIL Image from WebDataset
            page_features = sample['features']
            feature_lengths = sample['feature_lengths']
            
            panels = metadata.get('panels', [])
            if not panels:
                logger.debug(f"No panels found for page {sample.get('__key__', 'unknown')}")
                return []
            
            panel_samples = []
            
            # Extract ALL panels from the page
            for panel_idx, panel_info in enumerate(panels):
                try:
                    # Extract panel image from full page
                    panel_image = self._extract_panel_from_page(full_page_image, panel_info)
                    if panel_image is None:
                        logger.debug(f"Failed to extract panel {panel_idx}")
                        continue
                    
                    # Apply image transform
                    if self.image_transform:
                        panel_image = self.image_transform(panel_image)
                    
                    # Extract features for this specific panel
                    panel_features = self._extract_panel_features(
                        page_features, feature_lengths, panel_idx, len(panels)
                    )
                    
                    # Create panel sample
                    panel_sample = {
                        'image': panel_image,
                        'features': panel_features,
                        'metadata': {
                            'page_key': sample.get('__key__', 'unknown'),
                            'panel_idx': panel_idx,
                            'panel_info': panel_info,
                            'page_class': metadata.get('page_class', ''),
                            'total_panels': len(panels)
                        }
                    }
                    
                    panel_samples.append(panel_sample)
                    
                except Exception as e:
                    logger.debug(f"Error extracting panel {panel_idx}: {e}")
                    continue
            
            logger.debug(f"Successfully extracted {len(panel_samples)} panels from page {sample.get('__key__', 'unknown')}")
            return panel_samples
            
        except Exception as e:
            logger.debug(f"Error extracting panels: {e}")
            return []
    
    def _extract_panel_from_page(self, page_image: Image.Image, panel_info: Dict) -> Optional[Image.Image]:
        """Extract individual panel from full page using bounding box"""
        try:
            bbox = panel_info.get('bbox')
            if not bbox or len(bbox) != 4:
                logger.info(f"Invalid bbox: {bbox}")
                return None
            
            x1, y1, x2, y2 = bbox
            page_width, page_height = page_image.size
            logger.info(f"Page size: {page_width}x{page_height}, bbox: {bbox}")
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(page_width - 1, int(x1)))
            y1 = max(0, min(page_height - 1, int(y1)))
            x2 = max(x1 + 1, min(page_width, int(x2)))
            y2 = max(y1 + 1, min(page_height, int(y2)))
            
            logger.info(f"Adjusted bbox: ({x1}, {y1}, {x2}, {y2})")
            
            # Crop the panel from the full page
            panel_image = page_image.crop((x1, y1, x2, y2))
            logger.info(f"Cropped panel size: {panel_image.size}")
            
            # Resize panel to consistent size for batching
            target_size = (256, 256)
            panel_image = panel_image.resize(target_size, Image.LANCZOS)
            
            return panel_image
            
        except Exception as e:
            logger.info(f"Failed to extract panel: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _extract_panel_features(self, page_features: Dict, feature_lengths: Dict, 
                               panel_idx: int, total_panels: int) -> Dict[str, torch.Tensor]:
        """Extract features for a specific panel from page-level features"""
        panel_features = {}
        
        for feature_id, features in page_features.items():
            spec = self.feature_specs[feature_id]
            
            try:
                if spec.category == "txt":
                    # Textual features are per-panel
                    if spec.granularity == "seq":
                        # Sequence features: [num_panels, max_len, dim]
                        if features.dim() == 3 and features.shape[0] == total_panels:
                            panel_features[feature_id] = features[panel_idx]  # [max_len, dim]
                        else:
                            # Fallback: use first panel's features
                            panel_features[feature_id] = features[0] if features.dim() >= 2 else features.unsqueeze(0)
                    else:
                        # Fixed-length features: [num_panels, dim]
                        if features.dim() == 2 and features.shape[0] == total_panels:
                            panel_features[feature_id] = features[panel_idx:panel_idx+1]  # [1, dim]
                        else:
                            # Fallback: use first feature
                            panel_features[feature_id] = features[0:1] if features.dim() >= 2 else features.unsqueeze(0)
                            
                elif spec.category == "img":
                    # Visual features should be per-panel
                    if features.dim() == 2 and features.shape[0] == total_panels:
                        # Per-panel format: [num_panels, dim]
                        panel_features[feature_id] = features[panel_idx:panel_idx+1]  # [1, dim]
                    else:
                        # Per-page format: replicate for all panels
                        panel_features[feature_id] = features[0:1] if features.dim() >= 2 else features.unsqueeze(0)
                
            except Exception as e:
                logger.debug(f"Error extracting {feature_id} for panel {panel_idx}: {e}")
                # Create dummy feature as fallback
                dummy_tensor = torch.zeros(1, spec.hidden_dim)
                panel_features[feature_id] = dummy_tensor
        
        return panel_features
    
    def _process_textual_data(self, data: Dict, spec) -> Tuple[torch.Tensor, int]:
        """Process textual NPZ data (already decoded by WebDataset)"""
        model = spec.model
        granularity = spec.granularity
        
        if model == "bert":
            if granularity == "cls":
                # BERT CLS features: [num_panels, 768] - stored as 'features' key
                features = torch.tensor(data['features'], dtype=torch.float32)
                original_length = features.shape[0]  # num_panels
            elif granularity == "seq":
                # BERT sequence features: sentence_0, sentence_1, etc.
                num_panels = int(data['num_sentences'])
                features = []
                original_lengths = []
                
                for panel_idx in range(num_panels):
                    sentence_key = f'sentence_{panel_idx}'
                    if sentence_key in data:
                        panel_tensor = torch.tensor(data[sentence_key], dtype=torch.float32)
                        original_length = panel_tensor.shape[0]
                        
                        # Pad/truncate to max length
                        max_len = spec.num_tokens
                        if original_length > max_len:
                            panel_tensor = panel_tensor[:max_len]
                            original_length = max_len
                        elif original_length < max_len:
                            padding = torch.zeros(max_len - original_length, panel_tensor.shape[1], dtype=torch.float32)
                            panel_tensor = torch.cat([panel_tensor, padding], dim=0)
                        
                        features.append(panel_tensor)
                        original_lengths.append(original_length)
                    else:
                        dummy_tensor = torch.zeros(spec.num_tokens, spec.hidden_dim, dtype=torch.float32)
                        features.append(dummy_tensor)
                        original_lengths.append(0)
                
                features = torch.stack(features)  # [num_panels, max_len, dim]
                original_length = original_lengths  # List of lengths per panel
            else:
                raise ValueError(f"Unsupported BERT granularity: {granularity}")
                
        elif model == "t5":
            if granularity in data:
                features = torch.tensor(data[granularity], dtype=torch.float32)
                original_length = features.shape[0]  # num_panels
            else:
                raise ValueError(f"T5 pooling type '{granularity}' not found in NPZ file. Available keys: {list(data.keys())}")
                
        elif model == "clip":
            if granularity == "seq":
                # CLIP sequence features: sentence_0, sentence_1, etc.
                num_panels = int(data['num_sentences'])
                features = []
                original_lengths = []
                
                for panel_idx in range(num_panels):
                    sentence_key = f'sentence_{panel_idx}'
                    if sentence_key in data:
                        panel_tensor = torch.tensor(data[sentence_key], dtype=torch.float32)
                        original_length = panel_tensor.shape[0]
                        
                        # Pad/truncate to max length
                        max_len = spec.num_tokens
                        if original_length > max_len:
                            panel_tensor = panel_tensor[:max_len]
                            original_length = max_len
                        elif original_length < max_len:
                            padding = torch.zeros(max_len - original_length, panel_tensor.shape[1], dtype=torch.float32)
                            panel_tensor = torch.cat([panel_tensor, padding], dim=0)
                        
                        features.append(panel_tensor)
                        original_lengths.append(original_length)
                    else:
                        dummy_tensor = torch.zeros(spec.num_tokens, spec.hidden_dim, dtype=torch.float32)
                        features.append(dummy_tensor)
                        original_lengths.append(0)
                
                features = torch.stack(features)  # [num_panels, max_len, dim]
                original_length = original_lengths  # List of lengths per panel
            else:
                raise ValueError(f"Unsupported CLIP text granularity: {granularity}")
        else:
            raise ValueError(f"Unsupported textual model: {model}")
            
        return features, original_length
    
    def _process_visual_data(self, data: Dict, spec) -> Tuple[torch.Tensor, int]:
        """Process visual NPZ data (already decoded by WebDataset)"""
        model = spec.model
        granularity = spec.granularity
        
        if model == 'clip':
            if granularity == "hidden":
                features = torch.tensor(data['hidden'], dtype=torch.float32)  # [num_panels, 1280]
                original_length = features.shape[0]  # Number of panels
            elif granularity == "projection": 
                features = torch.tensor(data['projection'], dtype=torch.float32)  # [num_panels, 1024]
                original_length = features.shape[0]  # Number of panels
            else:
                raise ValueError(f"Unknown CLIP granularity: {granularity}")
                
        elif model == 'dino':
            if granularity == "hidden":
                features = torch.tensor(data['hidden'], dtype=torch.float32)  # [num_panels, 768]
                original_length = features.shape[0]  # Number of panels
            else:
                raise ValueError(f"Unknown DINO granularity: {granularity}")
        else:
            raise ValueError(f"Unsupported visual model: {model}")
            
        return features, original_length


def create_webdataset_pipeline(tar_paths: List[str],
                             feature_config: FeatureConfig,
                             batch_size: int = 32,
                             num_workers: int = 4,
                             image_transform=None,
                             filter_classes: List[str] = None,
                             shuffle_buffer_size: int = 100) -> torch.utils.data.DataLoader:
    """
    Create a WebDataset pipeline with sophisticated UnifiedTarCollator batching
    
    This gives you the best of both worlds:
    - WebDataset: Automatic file grouping, streaming, feature filtering
    - UnifiedTarCollator: Advanced padding, tensor processing, feature mapping
    
    Pipeline flow:
    1. WebDataset loads & filters pages by class and required features
    2. WebDataset extracts panels and applies image transforms
    3. UnifiedTarCollator handles sophisticated batching with proper padding
    4. Output: (images, features) ready for FeatureMapper & model
    """
    
    # Create pipeline
    pipeline = WebDatasetPipeline(
        feature_config=feature_config,
        image_transform=image_transform,
        filter_classes=filter_classes,
        shuffle_buffer_size=shuffle_buffer_size
    )
    
    # Create dataset
    dataset = pipeline.create_dataset(tar_paths)
    
    # Create sophisticated collator using UnifiedTarCollator
    # Note: Don't pass image_transform here since WebDataset pipeline already handles it
    collator = UnifiedTarCollator(
        feature_config=feature_config,
        transform=None,  # WebDataset pipeline already applied transforms
        filter_classes=filter_classes
    )
    
    def collate_fn(batch):
        """
        Advanced collate function using UnifiedTarCollator
        
        Converts WebDataset samples to UnifiedTarCollator format, then uses
        sophisticated batching with proper padding management.
        
        Returns:
            images: [B, C, H, W] tensor  
            features: Dict[feature_id, tensor] - PROPERLY PADDED, ready for model
            masks: Dict[feature_id, mask] - Padding masks (True=valid, False=padding)
        """
        if not batch:
            return torch.empty(0), {}, {}
        
        # Convert WebDataset samples to UnifiedTarCollator format
        collator_samples = []
        for sid, sample in enumerate(batch):
            # assert type(sample) != list, f"in batch {batch} the element {sid} is list: {sample}"
            # Convert to the format expected by UnifiedTarCollator.collate_batch()
            collator_sample = {
                'image': sample['image'],  # PIL Image or tensor
                'features': sample['features'],  # Dict[feature_id, tensor]
                'feature_lengths': {
                    feature_id: tensor.shape[0] if tensor.dim() > 1 else 1
                    for feature_id, tensor in sample['features'].items()
                },
                'metadata': sample.get('metadata', {}),
            }
            collator_samples.append(collator_sample)
        
        # Use UnifiedTarCollator's sophisticated batching
        return collator.collate_batch(collator_samples)
    
    # Create DataLoader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
        pin_memory=True
    )
    
    # Add performance logging hook
    original_iter = dataloader.__iter__
    def iter_with_logging():
        iterator = original_iter()
        try:
            for batch in iterator:
                yield batch
        finally:
            # Log final performance when iteration ends
            pipeline.log_final_performance()
    
    dataloader.__iter__ = iter_with_logging
    
    return dataloader


def collect_tar_files_from_group(group_dir: str, pattern: str = "*.tar") -> List[str]:
    """Collect all tar files from a group directory"""
    import glob
    import os
    
    tar_files = glob.glob(os.path.join(group_dir, pattern))
    tar_files.sort()  # Consistent ordering
    
    return tar_files
