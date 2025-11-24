"""
DEPRECATED: This dataloader is deprecated in favor of the new webdataset-based loader.

Please use utils.webdataset_loader.WebDatasetComicLoader instead.

The new webdataset loader provides:
- Direct streaming from tar files
- Better memory efficiency
- Simpler code structure
- Same feature interface through UnifiedFeatureManager

To migrate, use:
    from utils.data import build_panel_dataset  # Uses webdataset internally
    from utils.data import build_streaming_panel_dataset  # For pure streaming

The old DCMFilteredPanelDataset class is kept for backward compatibility
but should not be used for new code.
"""

import os
import json
import glob
from tqdm import tqdm
from PIL import Image, UnidentifiedImageError
from typing import List, Optional, Callable, Union

import torch
import pandas as pd
import torch.utils.data as data

from utils.unified_feature_system import EnhancedFeatureData, InstanceType, UnifiedFeatureManager, UnifiedFeatureAlignmentManager

# === Helper Classes and Functions ===
def create_correct_path(image_path: str,  comic_no: str, page_no: str):
    return os.path.join(image_path, comic_no, f"{page_no}.jpg")

def feature_batch_collate_fn(batch):
    """
    Custom collate function that wraps label_B in FeatureBatch objects.
    
    This ensures both training and evaluation dataloaders consistently provide
    FeatureBatch objects, eliminating the need for manual conversion.
    
    Args:
        batch: List of (image, label_B) tuples from dataset.__getitem__
        
    Returns:
        Tuple of (batched_images, batched_labels) where batched_labels is a FeatureBatch
    """
    from utils.feature_mapper import FeatureBatch
    
    # Separate images and labels
    images, labels = zip(*batch)
    
    # Stack images using default collation
    batched_images = torch.stack(images, dim=0)
    
    # Convert list of label dicts to batched format
    # Each label is a dict like {'textual': {...}, 'visual': {...}}
    batched_label_dict = {}
    
    for modality in labels[0].keys():  # e.g., 'textual', 'visual'
        batched_label_dict[modality] = {}
        
        for feature_type in labels[0][modality].keys():  # e.g., 'bert', 'clip_hglobal'
            # Stack features and padding masks separately
            features_list = [label[modality][feature_type]['features'] for label in labels]
            masks_list = [label[modality][feature_type]['padding_mask'] for label in labels]
            
            batched_label_dict[modality][feature_type] = {
                'features': torch.stack(features_list, dim=0),
                'padding_mask': torch.stack(masks_list, dim=0)
            }
    
    # Wrap in FeatureBatch
    batched_labels = FeatureBatch(batched_label_dict)
    
    return batched_images, batched_labels

class DCMFilteredPanelDataset(data.Dataset):
    """
    DEPRECATED: Use utils.webdataset_loader.WebDatasetComicLoader instead.
    
    A dataset for DCM22k comic panels with BookBERT filtering and FasterRCNN detections.
    Uses the factory pattern for feature loading and alignment.
    """
    def __init__(self, 
                 images_dir="data/datasets/dcm_22k/images",
                 fasterrcnn_dir="data/datasets/dcm_22k/detection/fasterrcnn", 
                 index_dir="data/datasets/dcm_22k/_indexes/chunks_index_adjusted",
                 override=False,
                 transform=None, 
                 min_panels_first_page=3,
                 chunk_ids=None,  # Changed from chunk_id to chunk_ids (list)
                 num_chunks=45,
                 max_panels_per_chunk=None,
                 feature_manager=None):  # MANDATORY: UnifiedFeatureManager required for training
        
        self.images_dir = images_dir
        self.fasterrcnn_dir = fasterrcnn_dir
        self.index_dir = index_dir
        self.transform = transform
        self.override = override
        self.feature_manager = feature_manager
        
        # Validate mandatory feature_manager
        if feature_manager is None:
            raise ValueError("UnifiedFeatureManager is mandatory for DCMFilteredPanelDataset. This dataset is designed for feature-based training.")
        
        # Handle chunk_ids parameter - convert single int to list for backward compatibility
        if chunk_ids is None:
            chunk_ids = [0]  # Default to chunk 0
        elif isinstance(chunk_ids, int):
            chunk_ids = [chunk_ids]  # Convert single int to list
        elif isinstance(chunk_ids, str):
            chunk_ids = [int(x.strip()) for x in chunk_ids.split(',')]
        
        self.chunk_ids = chunk_ids
        print(f"Loading DCMFilteredPanelDataset for chunks {chunk_ids} (total {num_chunks} chunks)")
        
        # Step 1: Load BookBERT classifications for all books (OPTIMIZED)
        print("Loading BookBERT classifications...")
        bookbert_classifications = self._load_bookbert_classifications(images_dir)
        print(f"Loaded {len(bookbert_classifications)} page classifications")
        
        # Step 2: Load image indexes for all requested chunks
        print(f"Loading image indexes for chunks {chunk_ids}...")
        all_index_dfs = []
        for chunk_id in chunk_ids:
            index_file = os.path.join(index_dir, f"chunk_index_{chunk_id:02d}.csv")
            if not os.path.exists(index_file):
                print(f"Warning: Index file not found: {index_file}, skipping chunk {chunk_id}")
                continue
            
            try:
                index_df = pd.read_csv(index_file)
                index_df = index_df[index_df['image_exists'] == True]
                print(f"Loaded {len(index_df)} images for chunk {chunk_id}")
                all_index_dfs.append(index_df)
            except Exception as e:
                print(f"Warning: Error loading index file {index_file}: {e}")
                continue
        
        if not all_index_dfs:
            raise ValueError(f"No valid index files found for chunks {chunk_ids}")
        
        # Combine all index dataframes
        combined_index_df = pd.concat(all_index_dfs, ignore_index=True)
        print(f"Combined total: {len(combined_index_df)} images across {len(chunk_ids)} chunks")
        
        # TEMPORARY DEBUG: Skip BookBERT filtering if no classifications found
        if len(bookbert_classifications) == 0:
            print("DEBUG MODE: Skipping BookBERT filtering - using all pages for debugging")
            # Use a simple approach: take a small subset for faster debugging
            limited_index_df = combined_index_df.head(1000)
            print(f"DEBUG: Using {len(limited_index_df)} pages for debugging")
            # Create the required 'key' column
            limited_index_df['key'] = (
                limited_index_df['comic_no'].astype(str) + '_' + 
                limited_index_df['page_no'].astype(str).str.zfill(3)
            )
            filtered_pages = limited_index_df
        else:
            # Step 3: Apply BookBERT filtering
            print("Applying BookBERT filtering...")
            filtered_pages = self._apply_bookbert_filtering(combined_index_df, bookbert_classifications)
        
        print(f"After BookBERT filtering: {len(filtered_pages)} pages")
        
        # Step 4: Load FasterRCNN detections for all requested chunks
        print("Loading FasterRCNN detections...")
        all_detection_dfs = []
        for chunk_id in chunk_ids:
            fasterrcnn_file = os.path.join(fasterrcnn_dir, f"{chunk_id:02d}_{num_chunks}", f"fasterrcnn_panels-{chunk_id:02d}_{num_chunks}_rank*.csv")
            detection_files = glob.glob(fasterrcnn_file)
            if not detection_files:
                # Try without rank suffix
                fasterrcnn_file = os.path.join(fasterrcnn_dir, f"{chunk_id:02d}_{num_chunks}", f"fasterrcnn_panels-{chunk_id:02d}_{num_chunks}.csv")
                if os.path.exists(fasterrcnn_file):
                    detection_files = [fasterrcnn_file]
                else:
                    print(f"Warning: No FasterRCNN detection files found for chunk {chunk_id}: {fasterrcnn_file}")
                    continue
            
            # Load and combine all detection files for this chunk
            chunk_detection_dfs = []
            for det_file in detection_files:
                try:
                    df = pd.read_csv(det_file)
                    # Handle column naming issues
                    if len(df.columns) >= 7:
                        df.columns = ['comic_no', 'page_no', 'detection_no', 'x1', 'y1', 'x2', 'y2'][:len(df.columns)]
                        df = df.dropna(subset=['comic_no', 'page_no', 'detection_no'])
                        chunk_detection_dfs.append(df[['comic_no', 'page_no', 'detection_no', 'x1', 'y1', 'x2', 'y2']])
                except Exception as e:
                    print(f"Warning: Error loading {det_file}: {e}")
                    continue
            
            if chunk_detection_dfs:
                chunk_detections = pd.concat(chunk_detection_dfs, ignore_index=True)
                all_detection_dfs.append(chunk_detections)
                print(f"Loaded {len(chunk_detections)} panel detections for chunk {chunk_id}")
        
        if not all_detection_dfs:
            raise ValueError(f"No valid detection files found for chunks {chunk_ids}")
        
        # Combine all detection dataframes
        detections_df = pd.concat(all_detection_dfs, ignore_index=True)
        print(f"Combined total: {len(detections_df)} panel detections across {len(chunk_ids)} chunks")
        
        # Step 5: Merge detections with filtered pages
        detections_df['comic_no'] = detections_df['comic_no'].astype(int).astype(str)
        detections_df['page_no'] = detections_df['page_no'].astype(int).astype(str).str.zfill(3)
        detections_df['page_key'] = detections_df['comic_no'] + '_' + detections_df['page_no']
        
        # Filter detections to only include BookBERT-filtered pages
        filtered_page_keys = set(filtered_pages['key'])
        detections_df = detections_df[detections_df['page_key'].isin(filtered_page_keys)]
        print(f"After filtering detections to BookBERT pages: {len(detections_df)}")
        
        # Step 6: Merge with image paths
        self.df = pd.merge(detections_df, filtered_pages, left_on='page_key', right_on='key', how='inner')
        print(f"After merging with image paths: {len(self.df)}")
        
        # Add panel identifier
        self.df['panel_key'] = self.df['page_key'] + '_' + self.df['detection_no'].astype(str)
        
        # Step 7: Apply caption filtering if provided
        # TODO: add this back if needed
        
        # Step 8: Limit panels per chunk if specified
        if max_panels_per_chunk is not None and len(self.df) > max_panels_per_chunk * len(chunk_ids):
            total_limit = max_panels_per_chunk * len(chunk_ids)
            print(f"Limiting to {total_limit} panels total ({max_panels_per_chunk} per chunk × {len(chunk_ids)} chunks) from {len(self.df)}")
            self.df = self.df.head(total_limit)
        
        self.df = self.df.reset_index(drop=True)
        print(f"Final dataset size: {len(self.df)} panels from {len(chunk_ids)} chunks")
        
        # Step 9: Get features from the FeatureManager (factory pattern)
        print("Getting pre-computed features from feature manager...")
        text_features = self.feature_manager.get_loaded_features('textual')
        vision_features = self.feature_manager.get_loaded_features('visual')
        assert text_features is not None or vision_features is not None, "text_features and vision_features should not both be None"
        
        # Step 10: Fix dummy metadata and align features with panels using UnifiedFeatureAlignmentManager
        print("[DCMFilteredPanelDataset] Using unified feature alignment")
        self._process_unified_features(text_features, vision_features)
        
        print(f"Final dataset size after feature alignment: {len(self.df)} panels")

        
    def _process_unified_features(self, text_features, vision_features):
        """Process features using the new unified alignment system"""        
        # Initialize feature storage dictionaries
        self.aligned_text_features = {}
        self.aligned_vision_features = {}
        
        # Create panel keys from dataset
        panel_keys = (
            self.df['comic_no_x'].astype(str) + '_' + 
            self.df['page_no_x'].astype(str).str.zfill(3) + '_' + 
            self.df['detection_no'].astype(str)
        ).tolist()
        
        # Process text features (list of EnhancedFeatureData)
        if text_features is not None and len(text_features) > 0:
            print(f"Processing {len(text_features)} text feature types...")
            for feature_data in text_features:
                feature_type = feature_data.feature_type
                print(f"  Aligning {feature_type} text features...")
                
                # Align features with panels
                aligned_data, indices = UnifiedFeatureAlignmentManager.align_features_with_panels(
                    feature_data, panel_keys
                )
                
                # Remap indices to point to filtered feature data
                remapped_indices = self._remap_indices_to_filtered_data(indices)
                
                # Store aligned features
                self.aligned_text_features[feature_type] = {
                    'features': aligned_data.features,
                    'padding_mask': aligned_data.padding_mask,
                    'metadata': aligned_data.metadata,
                    'indices': remapped_indices
                }
                
                print(f"    Aligned {aligned_data.get_total_panels()} {feature_type} features")
        
        # Process vision features (list of EnhancedFeatureData)
        if vision_features is not None and len(vision_features) > 0:
            print(f"Processing {len(vision_features)} vision feature types...")
            for feature_data in vision_features:
                feature_type = feature_data.feature_type
                print(f"  Aligning {feature_type} vision features...")
                
                # Align features with panels
                aligned_data, indices = UnifiedFeatureAlignmentManager.align_features_with_panels(
                    feature_data, panel_keys
                )
                
                # Remap indices to point to filtered feature data
                remapped_indices = self._remap_indices_to_filtered_data(indices)
                
                # Store aligned features
                self.aligned_vision_features[feature_type] = {
                    'features': aligned_data.features,
                    'padding_mask': aligned_data.padding_mask,
                    'metadata': aligned_data.metadata,
                    'indices': remapped_indices
                }
                
                print(f"    Aligned {aligned_data.get_total_panels()} {feature_type} features")
        
        # Filter dataset to only include panels with available features
        self._filter_available_features()

    def _remap_indices_to_filtered_data(self, original_indices):
        """
        Remap indices from original feature data to filtered feature data positions.
        
        Args:
            original_indices: List of indices pointing to original feature data (with -1 for missing)
            
        Returns:
            List of indices pointing to positions in filtered feature data
        """
        # Create mapping from original indices to new positions
        valid_original_indices = [idx for idx in original_indices if idx != -1]
        index_mapping = {original_idx: new_pos for new_pos, original_idx in enumerate(valid_original_indices)}
        
        # Remap indices
        remapped_indices = []
        for original_idx in original_indices:
            if original_idx == -1:
                remapped_indices.append(-1)  # Keep -1 for missing features
            else:
                remapped_indices.append(index_mapping[original_idx])
        
        return remapped_indices
    
    def _filter_available_features(self):
        """Filter dataset to only include panels with available features from ALL configured categories"""
        available_indices = []
        
        # Get configured feature categories
        configured_categories = []
        if hasattr(self, 'aligned_text_features') and self.aligned_text_features:
            configured_categories.append('textual')
        if hasattr(self, 'aligned_vision_features') and self.aligned_vision_features:
            configured_categories.append('visual')
        
        if not configured_categories:
            print("WARNING: No feature categories configured!")
            return
        
        print(f"Using INTERSECTION logic: requiring features from ALL categories: {configured_categories}")
        
        for i in range(len(self.df)):
            has_all_categories = True
            
            # Check if we have textual features for this panel (if textual category is configured)
            if 'textual' in configured_categories:
                has_textual_feature = False
                for feature_type, feature_data in self.aligned_text_features.items():
                    if i < len(feature_data['indices']) and feature_data['indices'][i] != -1:
                        has_textual_feature = True
                        break
                
                if not has_textual_feature:
                    has_all_categories = False
            
            # Check if we have visual features for this panel (if visual category is configured)
            if 'visual' in configured_categories and has_all_categories:  # Only check if we haven't already failed
                has_visual_feature = False
                for feature_type, feature_data in self.aligned_vision_features.items():
                    if i < len(feature_data['indices']) and feature_data['indices'][i] != -1:
                        has_visual_feature = True
                        break
                
                if not has_visual_feature:
                    has_all_categories = False
            
            # Include panel only if it has features from ALL configured categories
            if has_all_categories:
                available_indices.append(i)
        
        print(f"Feature alignment (INTERSECTION): {len(self.df)} -> {len(available_indices)} panels with features from ALL categories {configured_categories}")
        
        # Filter dataframe
        self.df = self.df.iloc[available_indices].reset_index(drop=True)
        
        # Filter aligned feature indices to match the new dataframe
        if hasattr(self, 'aligned_text_features'):
            for feature_type in self.aligned_text_features:
                original_indices = self.aligned_text_features[feature_type]['indices']
                self.aligned_text_features[feature_type]['indices'] = [original_indices[i] for i in available_indices]
        
        if hasattr(self, 'aligned_vision_features'):
            for feature_type in self.aligned_vision_features:
                original_indices = self.aligned_vision_features[feature_type]['indices']
                self.aligned_vision_features[feature_type]['indices'] = [original_indices[i] for i in available_indices]
    
    def _check_has_text(self):
        """Check if text features are configured"""
        if self.feature_manager is None:
            return False
        return 'textual' in self.feature_manager.get_feature_categories()
    
    def _check_has_vision(self):
        """Check if vision features are configured"""
        if self.feature_manager is None:
            return False
        return 'visual' in self.feature_manager.get_feature_categories()

    def _load_bookbert_classifications(self, images_dir):
        """Load BookBERT classifications from all book directories"""
        classifications = {}
        
        # Get all book directories that actually exist in images_dir
        if not os.path.exists(images_dir):
            print(f"Warning: Images directory not found: {images_dir}")
            return classifications
        
        book_dirs = [d for d in os.listdir(images_dir) 
                    if os.path.isdir(os.path.join(images_dir, d)) and d.isdigit()]
        
        print(f"Found {len(book_dirs)} book directories in {images_dir}")
        
        # OPTIMIZATION: Only load BookBERT for books we'll actually use
        if hasattr(self, 'chunk_ids') and self.chunk_ids:
            books_in_chunks = set()
            for chunk_id in self.chunk_ids:
                index_file = os.path.join(self.index_dir, f"chunk_index_{chunk_id:02d}.csv")
                if os.path.exists(index_file):
                    try:
                        chunk_df = pd.read_csv(index_file, usecols=['comic_no'])
                        chunk_books = set(chunk_df['comic_no'].astype(str).unique())
                        books_in_chunks.update(chunk_books)
                        print(f"Chunk {chunk_id} contains {len(chunk_books)} books")
                    except Exception as e:
                        print(f"Warning: Could not scan chunk {chunk_id} for books: {e}")
            
            # Filter book_dirs to only those in our chunks
            book_dirs = [book_id for book_id in book_dirs if book_id in books_in_chunks]
            print(f"OPTIMIZATION: Only loading BookBERT for {len(book_dirs)} books (instead of all books)")
        
        loaded_count = 0
        for book_id in book_dirs:
            bookbert_file = os.path.join(images_dir, book_id, "bookbert.csv")
            if os.path.exists(bookbert_file):
                try:
                    df = pd.read_csv(bookbert_file)
                    if not df.empty:
                        # Handle different possible column names for page classification
                        classification_col = None
                        for col_name in ['page_classification', 'page_class', 'class']:
                            if col_name in df.columns:
                                classification_col = col_name
                                break
                        
                        if classification_col is None:
                            print(f"Warning: No recognized classification column found in {bookbert_file}")
                            continue
                        
                        # Create page key as comic_no_page_no format  
                        df['comic_no'] = book_id
                        df['page_key'] = df['comic_no'] + '_' + df['page_no'].astype(str).str.zfill(3)
                        
                        # Store classifications by page_key
                        for _, row in df.iterrows():
                            page_key = row['page_key']
                            classifications[page_key] = row[classification_col]
                        
                        loaded_count += 1
                        if loaded_count % 100 == 0:
                            print(f"Loaded BookBERT for {loaded_count}/{len(book_dirs)} books...")
                            
                except Exception as e:
                    print(f"Warning: Error reading {bookbert_file}: {e}")
                    continue
        
        print(f"Successfully loaded BookBERT classifications for {loaded_count} books")
        return classifications
    
    def _apply_bookbert_filtering(self, index_df, bookbert_classifications):
        """Apply BookBERT filtering to keep only story and first-page classes"""
        filtered_pages = []
        
        # If no BookBERT classifications were loaded, skip filtering and return all pages
        if not bookbert_classifications:
            print("WARNING: No BookBERT classifications found. Skipping BookBERT filtering.")
            return index_df.copy()
        
        # Create page_key from index_df if it doesn't exist
        if 'key' not in index_df.columns:
            if 'comic_no' in index_df.columns and 'page_no' in index_df.columns:
                index_df = index_df.copy()
                index_df['key'] = (
                    index_df['comic_no'].astype(str) + '_' + 
                    index_df['page_no'].astype(str).str.zfill(3)
                )
            else:
                print("WARNING: Cannot create page keys from index_df. Skipping BookBERT filtering.")
                return index_df.copy()
        
        for _, row in index_df.iterrows():
            page_key = row['key']
            
            if page_key not in bookbert_classifications:
                # For debug: include pages without classifications
                filtered_pages.append(row.to_dict())
                continue
            
            classification = bookbert_classifications[page_key]
            
            # If classification is just a string (from our optimized loader)
            if isinstance(classification, str):
                # Include story and first-page classifications
                if classification in ['story', 'first-page']:
                    filtered_pages.append(row.to_dict())
            else:
                # Legacy format: dict with 'consider' and 'class' keys
                if not classification.get('consider', True):
                    continue
                
                page_class = classification.get('class', '')
                
                # Include story pages and first-page
                if page_class in ['story', 'first-page']:
                    filtered_pages.append(row.to_dict())
        
        result_df = pd.DataFrame(filtered_pages) if filtered_pages else index_df.copy()
        return result_df
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            
            # Use _x columns which come from the detection data (more accurate)
            comic_no = str(row['comic_no_x'])
            page_no = str(row['page_no_x'])
            detection_no = str(row['detection_no'])
            panel_key = row['panel_key']
            
            x1, y1, x2, y2 = float(row['x1']), float(row['y1']), float(row['x2']), float(row['y2'])
            image_path = create_correct_path(self.images_dir, comic_no, page_no)
            
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"Error opening image {image_path}: {e}")
                image = Image.new("RGB", (1024, 1024), (0, 0, 0))
            
            # Crop panel with some error handling
            try:
                img_width, img_height = image.size
                
                # Ensure coordinates are within image bounds
                x1 = max(0, min(img_width - 1, x1))
                y1 = max(0, min(img_height - 1, y1))
                x2 = max(x1 + 1, min(img_width, x2))
                y2 = max(y1 + 1, min(img_height, y2))
                
                panel = image.crop((int(x1), int(y1), int(x2), int(y2)))
            except Exception as e:
                print(f"Error cropping panel {panel_key}: {e}")
                panel = Image.new("RGB", (256, 256), (0, 0, 0))
            
            # Store original panel dimensions before transformation
            orig_panel_width, orig_panel_height = panel.size
            orig_panel_area = orig_panel_width * orig_panel_height
            orig_aspect_ratio = orig_panel_width / orig_panel_height if orig_panel_height > 0 else 1.0
            
            if self.transform is not None:
                panel = self.transform(panel)
                
                panel_dims = {
                    'original_width': orig_panel_width,
                    'original_height': orig_panel_height,
                    'original_area': orig_panel_area,
                    'aspect_ratio': orig_aspect_ratio
                }
                
                if hasattr(panel, 'original_width'):
                    panel_dims.update({
                        'original_width': panel.original_width,
                        'original_height': panel.original_height,
                        'original_area': panel.original_area,
                        'aspect_ratio': panel.aspect_ratio,
                        'scale_factor_x': getattr(panel, 'scale_factor_x', 1.0),
                        'scale_factor_y': getattr(panel, 'scale_factor_y', 1.0),
                        'is_stretched': getattr(panel, 'is_stretched', False)
                    })
            else:
                panel_dims = {
                    'original_width': orig_panel_width,
                    'original_height': orig_panel_height,
                    'original_area': orig_panel_area,
                    'aspect_ratio': orig_aspect_ratio,
                    'scale_factor_x': 1.0,
                    'scale_factor_y': 1.0,
                    'is_stretched': False
                }
            
            # Build multimodal features dictionary using aligned features
            features = {}
            
            # Add text features if available
            if hasattr(self, 'aligned_text_features') and self.aligned_text_features:
                text_features_dict = {}
                for feature_type, feature_data in self.aligned_text_features.items():
                    if idx < len(feature_data['indices']) and feature_data['indices'][idx] != -1:
                        feature_idx = feature_data['indices'][idx]
                        text_features_dict[feature_type] = {
                            'features': feature_data['features'][feature_idx],
                            'padding_mask': feature_data['padding_mask'][feature_idx]
                        }
                
                if text_features_dict:
                    features['textual'] = text_features_dict
            
            # Add vision features if available
            if hasattr(self, 'aligned_vision_features') and self.aligned_vision_features:
                vision_features_dict = {}
                for feature_type, feature_data in self.aligned_vision_features.items():
                    if idx < len(feature_data['indices']) and feature_data['indices'][idx] != -1:
                        feature_idx = feature_data['indices'][idx]
                        vision_features_dict[feature_type] = {
                            'features': feature_data['features'][feature_idx],
                            'padding_mask': feature_data['padding_mask'][feature_idx]
                        }
                
                if vision_features_dict:
                    features['visual'] = vision_features_dict
            
            # Ensure we have at least one modality
            if not features:
                raise ValueError(f"No features available for sample {idx}. Check feature configuration and availability.")
            
            return panel, features
        except Exception as e:
            print(f"Unexpected error in __getitem__ for index {idx}: {e}")
            return None, None

class DotDict(dict):
    """Dictionary with attribute-style access."""
    def __getattr__(self, name):
        return self[name]
    
    def __setattr__(self, name, value):
        self[name] = value