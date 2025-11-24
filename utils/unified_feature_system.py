import os
import time
import torch
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple, Union
import pandas as pd
from dataclasses import dataclass
from enum import Enum
from tqdm import tqdm

class InstanceType(Enum):
    """Enumeration for different instance types"""
    SINGLE = "single"      # Single instance per panel (e.g., panel caption, panel image)
    MULTI = "multi"        # Multiple instances per panel (e.g., character detections, balloons)
    SEQUENCE = "sequence"  # Sequential instances (e.g., temporal features)
    GRAPH = "graph"        # Graph structures (e.g., spatial relationships)

class PathManager:
    def __init__(self, project_path=None, dataset_name=None):
        self.PROJECT_PATH = project_path
        self._dataset_name = dataset_name
        self.DATA_PATH = None
        self.ANNS_PATH = None
        self.IMAGES_PATH = None
        
        self._txt_feature_paths = None
        self._img_feature_paths = None
        self._det_feature_paths = None      # not implemented yet
        self._mask_feature_paths = None     # not implemented yet
        self._graph_feature_paths = None    # not implemented yet

    def set_paths(self):
        # if "SLURM_JOB_ID" in os.environ:
        self.PROJECT_PATH = "/home/cvc/cvc243982/projects/ARComix"
        self._dataset_name = "dcm_22k"
        # else:
        #     self.PROJECT_PATH = "/home/evivoli/projects.clean/ARComix"
        #     self._dataset_name = "dcm_22k.ty"

        self.DATA_PATH = os.path.join(self.PROJECT_PATH, "data", "datasets", self._dataset_name)
        self.ANNS_PATH = os.path.join(self.PROJECT_PATH, "data", "datasets", self._dataset_name, "anns")
        self.IMAGES_PATH = os.path.join(self.PROJECT_PATH, "data", "datasets", self._dataset_name, "images")

        self._txt_feature_paths = f'{self.DATA_PATH}/features/textual'
        self._img_feature_paths = f'{self.DATA_PATH}/features/visual'

@dataclass
class EnhancedFeatureData:
    """Enhanced feature data container supporting multi-instance features"""
    features: Union[torch.Tensor, List[List[torch.Tensor]]]  # Single or multi-instance
    padding_mask: Union[torch.Tensor, List[List[torch.Tensor]]]
    metadata: Any  # DataFrame or dict with panel metadata
    feature_type: str  # Specific feature (e.g., 'bert', 'characters', 'balloons')
    feature_category: str  # Category (e.g., 'textual', 'detection', 'segmentation')
    instance_type: InstanceType  # Type of instances
    config_info: Dict[str, Any]  # Additional config information

    def get_panel_features(self, panel_idx: int) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Get features for a specific panel, handling both single and multi-instance"""
        if self.instance_type == InstanceType.SINGLE:
            return self.features[panel_idx]
        elif self.instance_type == InstanceType.MULTI:
            return self.features[panel_idx]  # List of tensors for this panel
        else:
            raise NotImplementedError(f"Instance type {self.instance_type} not implemented")
    
    def get_num_instances(self, panel_idx: int) -> int:
        """Get number of instances for a panel (1 for single-instance features)"""
        if self.instance_type == InstanceType.SINGLE:
            return 1
        elif self.instance_type == InstanceType.MULTI:
            return len(self.features[panel_idx]) if panel_idx < len(self.features) else 0
        else:
            raise NotImplementedError(f"Instance type {self.instance_type} not implemented")
    
    def get_total_panels(self) -> int:
        """Get total number of panels"""
        if self.instance_type == InstanceType.SINGLE:
            return self.features.shape[0] if isinstance(self.features, torch.Tensor) else len(self.features)
        elif self.instance_type == InstanceType.MULTI:
            return len(self.features)
        else:
            raise NotImplementedError(f"Instance type {self.instance_type} not implemented")

    def get_patch_size(self) -> Optional[int]:
        """Get the patch size"""
        if isinstance(self.features, torch.Tensor):
            return self.features.shape[1]
        elif isinstance(self.features, list) and self.features and isinstance(self.features[0], torch.Tensor):
            return self.features[0].shape[1]
        return None


class BaseFeatureConfig(ABC):
    """Abstract base class for all feature configurations"""
    
    def __init__(self, spec: str, path_manager: PathManager):
        self.spec = spec
        self.path_manager = path_manager
        self.parse_config()
    
    @abstractmethod
    def parse_config(self):
        """Parse the configuration specification"""
        pass
    
    @abstractmethod
    def get_feature_dim(self) -> torch.Tensor:
        """Return the expected feature tensor shape"""
        pass
    
    @abstractmethod
    def get_data_path(self) -> str:
        """Return the path to feature data"""
        pass
    
    @abstractmethod
    def get_instance_type(self) -> InstanceType:
        """Return the instance type for this feature"""
        pass
    
    @abstractmethod
    def get_mapper_spec(self) -> Dict[str, Any]:
        """Return mapper specification for this feature type"""
        pass
    
    def get_identifier(self) -> str:
        """Get unique identifier for this config"""
        return f"{self.get_category()}.{self.spec}"
    
    @abstractmethod
    def get_category(self) -> str:
        """Get the feature category"""
        pass


class BaseFeatureLoader(ABC):
    """Enhanced abstract base class for all feature loaders"""
    
    def __init__(self, config: BaseFeatureConfig, path_manager: PathManager):
        self.config = config
        self.path_manager = path_manager
        self.feature_type = self.config.spec  # Use the spec as the feature type identifier
        self.feature_category = config.get_category()
        self.instance_type = config.get_instance_type()
        
    @abstractmethod
    def get_feature_paths(self, indexes: List[int], num_chunks: int) -> List[str]:
        """Generate list of feature file paths to load"""
        raise NotImplementedError('get_feature_paths is not implemented')
    
    @abstractmethod
    def load_feature_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Load a single feature file and return standardized format"""
        raise NotImplementedError('load_feature_file is not implemented')
    
    @abstractmethod
    def process_features(self, loaded_data: List[Dict[str, Any]]) -> EnhancedFeatureData:
        """Process loaded feature data into standardized EnhancedFeatureData format"""
        raise NotImplementedError('process_features is not implemented')
    
    @abstractmethod
    def create_dummy_metadata(self, num_samples: int) -> Any:
        """Create dummy metadata when real metadata is not available"""
        raise ValueError(f"No metadata available for {self.feature_category}/{self.feature_type} features. "
                        f"Metadata is required and dummy metadata creation has been disabled. "
                        f"Please ensure feature files contain valid metadata.")
    
    def load_features(self, indexes: List[int], num_chunks: int) -> EnhancedFeatureData:
        """Main loading method that orchestrates the entire process"""
        print(f"Loading {self.feature_category}/{self.feature_type} features for indexes {indexes}, {num_chunks} chunks each")
        
        # Get all file paths
        file_paths = self.get_feature_paths(indexes, num_chunks)
        
        if not file_paths:
            raise ValueError(f"No file paths found for {self.feature_category}/{self.feature_type} features. "
                           f"Cannot proceed without valid feature data.")
        
        # Load files in parallel with conservative worker count to prevent memory issues
        print(f"Loading {len(file_paths)} {self.feature_category}/{self.feature_type} feature files...")
        # Limit max workers based on number of chunks to prevent memory pressure and pickle truncation
        max_workers = min(len(file_paths), 4 if num_chunks >= 20 else 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Use tqdm to track progress of file loading
            loaded_data = list(tqdm(
                executor.map(self.load_feature_file, file_paths),
                total=len(file_paths),
                desc=f"Loading {self.feature_category}/{self.feature_type} files",
                unit="file"
            ))
        
        # Filter out None results
        valid_data = [data for data in loaded_data if data is not None]
        
        if len(valid_data) == 0:
            raise ValueError(f"No valid {self.feature_category}/{self.feature_type} features found! "
                           f"All feature files were either missing or invalid. Cannot proceed without metadata.")
        
        # Process features into standardized format
        print(f"Processing {len(valid_data)} {self.feature_category}/{self.feature_type} feature files...")
        feature_data = self.process_features(valid_data)
        
        print(f"Loaded {feature_data.get_total_panels()} {self.feature_category}/{self.feature_type} features")
        return feature_data
    
    def _create_empty_feature_data(self) -> EnhancedFeatureData:
        """Create empty feature data for this feature type"""
        raise ValueError(f"Cannot create empty feature data for {self.feature_category}/{self.feature_type}. "
                        f"Empty feature data would require dummy metadata, which has been disabled. "
                        f"Please ensure valid feature files with metadata are available.")
    
    def get_config_info(self) -> Dict[str, Any]:
        """Return configuration information for this feature type"""
        return {
            'feature_type': self.feature_type,
            'feature_category': self.feature_category,
            'instance_type': self.instance_type.value,
            'spec': self.config.spec,
        }


class FeatureRegistry:
    """Registry for all feature types and their loaders (Singleton Pattern)"""
    _instance = None
    _configs = {}
    _loaders = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FeatureRegistry, cls).__new__(cls)
        return cls._instance
    
    @classmethod
    def register_feature_type(cls, category: str, spec: str, config_class, loader_class):
        """Register a new feature type"""
        key = f"{category}.{spec}"
        cls._configs[key] = config_class
        cls._loaders[key] = loader_class
        print(f"[Registry] Registered feature type: {key}")
    
    @classmethod
    def get_config_class(cls, category: str, spec: str):
        """Get config class for a feature type"""
        key = f"{category}.{spec}"
        if key not in cls._configs:
            raise ValueError(f"Unknown feature type: {key}. Registered types: {list(cls._configs.keys())}")
        return cls._configs[key]
    
    @classmethod
    def get_loader_class(cls, category: str, spec: str):
        """Get loader class for a feature type"""
        key = f"{category}.{spec}"
        if key not in cls._loaders:
            raise ValueError(f"Unknown feature type: {key}. Registered types: {list(cls._loaders.keys())}")
        return cls._loaders[key]
    
    @classmethod
    def list_registered_types(cls) -> List[str]:
        """List all registered feature types"""
        return list(cls._configs.keys())


@dataclass
class FeatureInstance:
    """Encapsulates a single feature type with its config, loader, and data (Strategy Pattern)"""
    category: str  # 'textual', 'visual', 'detection', etc.
    spec: str  # 'bert', 'characters', etc.
    config: BaseFeatureConfig
    loader: BaseFeatureLoader
    data: Optional[EnhancedFeatureData] = None
    
    def load_features(self, indexes: List[int], num_chunks: int) -> EnhancedFeatureData:
        """Load features for this instance"""
        self.data = self.loader.load_features(indexes, num_chunks)
        return self.data
    
    def get_identifier(self) -> str:
        """Get unique identifier for this feature instance"""
        return f"{self.category}.{self.spec}"


class UnifiedFeatureManager:
    """Unified manager for arbitrary number and types of features (Composite Pattern)"""
    
    def __init__(self, features_config: Dict[str, List[str]], args, path_manager: PathManager):
        """
        Initialize with generalized features configuration
        
        Args:
            features_config: Dict mapping categories to feature lists, e.g.:
                {
                    "txt": ["bert_cls", "clip_seq", "t5_mean"],
                    "img": ["clip_hidden", "dino_hidden"],
                    # "detection": ["characters", "balloons"],
                    # "segmentation": ["balloon_masks"],
                    # "graph": ["panel_graph"]
                }
            args: Arguments containing data_path and other settings
        """
        self.features_config = features_config
        self.args = args
        self.path_manager = path_manager
        self.feature_instances = []
        self.loaded_features = None
        self._initial_patch_size = None
        
        # Create feature instances for each configured feature
        for category, feature_list in features_config.items():
            for spec in feature_list:
                instance = self._create_feature_instance(category, spec, self.path_manager)
                self.feature_instances.append(instance)
        
        print(f"[UnifiedFeatureManager] Initialized with {len(self.feature_instances)} feature instances:")
        for instance in self.feature_instances:
            print(f"  - {instance.get_identifier()}")
    
    def _create_feature_instance(self, category: str, spec: str, path_manager) -> FeatureInstance:
        """Create a feature instance using the registry"""
        try:
            config_class = FeatureRegistry.get_config_class(category, spec)
            loader_class = FeatureRegistry.get_loader_class(category, spec)
            
            assert path_manager.DATA_PATH is not None, "DATA_PATH is not set"

            config = config_class(spec, path_manager)
            loader = loader_class(config, path_manager)
            
            return FeatureInstance(
                category=category,
                spec=spec,
                config=config,
                loader=loader
            )
        except ValueError as e:
            print(f"ERROR: Failed to create feature instance for {category}.{spec}: {e}")
            raise
    
    def load_features(self, indexes: List[int], num_chunks: int) -> Dict[str, List[EnhancedFeatureData]]:
        """
        Load all configured features with memory optimization
        
        Returns:
            Dict mapping category names to lists of EnhancedFeatureData
        """
        start_time = time.time()
        print(f"Starting unified feature loading for {len(indexes)} indexes, {num_chunks} chunks each")
        
        # Add memory optimization for large chunk loads
        if num_chunks >= 20:
            print(f"WARNING: Loading {num_chunks} chunks - using memory optimization mode")
            import gc
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Load features for all instances
        loaded_features = {}
        
        for instance in tqdm(self.feature_instances, desc="Loading feature types", unit="feature"):
            print(f"\nLoading {instance.get_identifier()}...")
            try:
                feature_data = instance.load_features(indexes, num_chunks)
                
                # Group by category
                if instance.category not in loaded_features:
                    loaded_features[instance.category] = []
                loaded_features[instance.category].append(feature_data)
                
                # Force garbage collection after each feature type when loading many chunks
                if num_chunks >= 20:
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
            except Exception as e:
                print(f"ERROR loading {instance.get_identifier()}: {e}")
                print(f"Continuing with remaining features...")
                continue
        
        total_time = time.time() - start_time
        print(f"\nUnified feature loading completed in {total_time:.2f}s")
        
        # Log summary
        for category, feature_list in loaded_features.items():
            print(f"{category}: {len(feature_list)} feature types loaded")
            for feature_data in feature_list:
                print(f"  - {feature_data.feature_type}: {feature_data.get_total_panels()} panels")
        
        self.loaded_features = loaded_features
        return self.loaded_features
    
    # def load_iterative_features(self, indexes: List[int], num_chunks: int) -> Dict[str, List[EnhancedFeatureData]]:
        

    def load_features_memory_safe(self, indexes: List[int], num_chunks: int, batch_size: int = 10) -> Dict[str, List[EnhancedFeatureData]]:
        """
        Memory-safe feature loading that processes indexes in smaller batches
        Recommended when loading all chunks (45) to prevent memory issues
        
        Args:
            indexes: List of chunk indexes to load
            num_chunks: Total number of chunks (45 for text, 20 for images)
            batch_size: Number of indexes to process at once (default: 10)
            
        Returns:
            Dict mapping category names to lists of EnhancedFeatureData
        """
        if len(indexes) <= batch_size:
            # Small number of indexes, use regular loading
            return self.load_features(indexes, num_chunks)
        
        start_time = time.time()
        print(f"Starting MEMORY-SAFE feature loading for {len(indexes)} indexes in batches of {batch_size}")
        print(f"Processing {num_chunks} chunks each - this may take longer but uses less memory")
        
        # Initialize result structure
        loaded_features = {}
        
        # Process indexes in batches
        for batch_start in range(0, len(indexes), batch_size):
            batch_end = min(batch_start + batch_size, len(indexes))
            batch_indexes = indexes[batch_start:batch_end]
            
            print(f"\n--- Processing batch {batch_start//batch_size + 1}/{(len(indexes)-1)//batch_size + 1}: indexes {batch_indexes} ---")
            
            # Load features for this batch
            batch_features = self.load_features(batch_indexes, num_chunks)
            
            # Merge with accumulated results
            for category, feature_list in batch_features.items():
                if category not in loaded_features:
                    loaded_features[category] = [None] * len(feature_list)
                
                # Merge each feature type
                for i, feature_data in enumerate(feature_list):
                    if loaded_features[category][i] is None:
                        # First batch - initialize
                        loaded_features[category][i] = feature_data
                    else:
                        # Subsequent batches - concatenate
                        loaded_features[category][i] = self._concatenate_feature_data(
                            loaded_features[category][i], feature_data
                        )
            
            # Force cleanup after each batch
            import gc
            del batch_features
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        total_time = time.time() - start_time
        print(f"\nMemory-safe feature loading completed in {total_time:.2f}s")
        
        # Log summary
        for category, feature_list in loaded_features.items():
            print(f"{category}: {len(feature_list)} feature types loaded")
            for feature_data in feature_list:
                print(f"  - {feature_data.feature_type}: {feature_data.get_total_panels()} panels")
        
        self.loaded_features = loaded_features
        return self.loaded_features

    def _concatenate_feature_data(self, data1: EnhancedFeatureData, data2: EnhancedFeatureData) -> EnhancedFeatureData:
        """Concatenate two EnhancedFeatureData objects"""
        # For single instance features, concatenate tensors
        if data1.instance_type == InstanceType.SINGLE:
            if isinstance(data1.features, torch.Tensor) and isinstance(data2.features, torch.Tensor):
                concatenated_features = torch.cat([data1.features, data2.features], dim=0)
                concatenated_masks = torch.cat([data1.padding_mask, data2.padding_mask], dim=0)
            else:
                # Handle list case
                concatenated_features = data1.features + data2.features if isinstance(data1.features, list) else [data1.features, data2.features]
                concatenated_masks = data1.padding_mask + data2.padding_mask if isinstance(data1.padding_mask, list) else [data1.padding_mask, data2.padding_mask]
        else:
            # For multi-instance features, concatenate lists
            concatenated_features = data1.features + data2.features
            concatenated_masks = data1.padding_mask + data2.padding_mask
        
        # Concatenate metadata if it's a DataFrame
        if hasattr(data1.metadata, 'append') or hasattr(data1.metadata, 'concat'):
            import pandas as pd
            if isinstance(data1.metadata, pd.DataFrame) and isinstance(data2.metadata, pd.DataFrame):
                concatenated_metadata = pd.concat([data1.metadata, data2.metadata], ignore_index=True)
            else:
                concatenated_metadata = data1.metadata  # Fallback
        else:
            concatenated_metadata = data1.metadata  # Fallback
        
        return EnhancedFeatureData(
            features=concatenated_features,
            padding_mask=concatenated_masks,
            metadata=concatenated_metadata,
            feature_type=data1.feature_type,
            feature_category=data1.feature_category,
            instance_type=data1.instance_type,
            config_info=data1.config_info
        )
    
    def get_feature_categories(self) -> List[str]:
        """Get list of all configured feature categories"""
        return list(self.features_config.keys())
    
    def get_features_for_category(self, category: str) -> List[FeatureInstance]:
        """Get list of feature instances for a category"""
        return [instance for instance in self.feature_instances if instance.category == category]

    def get_loaded_features(self, category: str) -> Optional[List[EnhancedFeatureData]]:
        """Get loaded features for a category"""
        if self.loaded_features is None:
            return None
        return self.loaded_features.get(category, None)
    
    def has_category(self, category: str) -> bool:
        """Check if a category is configured"""
        return category in self.features_config and len(self.features_config[category]) > 0
    
    def get_feature_instance(self, category: str, spec: str) -> Optional[FeatureInstance]:
        """Get a specific feature instance"""
        for instance in self.feature_instances:
            if instance.category == category and instance.spec == spec:
                return instance
        return None
    
    def get_raw_token_count(self) -> int:
        """Get the raw total number of tokens from all features (without any padding)"""
        token_count = 0
        for instance in self.feature_instances:
            if instance.data is not None:
                token_count += instance.data.get_patch_size()
        return token_count

    def get_initial_patch_size(self) -> Optional[int]:
        """Get the initial patch size, sum of all feature patch sizes (DEPRECATED - use get_raw_token_count)"""
        # Keep for backward compatibility, but remove the squaring logic
        return self.get_raw_token_count()

    @property
    def initial_patch_size(self):
        """DEPRECATED: Use get_raw_token_count() instead"""
        return self.get_raw_token_count()


class UnifiedFeatureAlignmentManager:
    """Enhanced alignment manager for multi-instance features"""
    
    @staticmethod
    def create_panel_keys(metadata: pd.DataFrame) -> List[str]:
        """Create standardized panel keys from metadata using vectorized operations"""
        print(f"Creating panel keys for {len(metadata)} panels using vectorized operations...")
        
        # Validate that required columns exist
        required_cols = ['comic_no', 'page_no', 'panel_no']
        missing_cols = [col for col in required_cols if col not in metadata.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in metadata: {missing_cols}")
        
        # Check for invalid comic_no values in bulk
        invalid_comic_mask = (metadata['comic_no'] == 'unknown') | metadata['comic_no'].isna()
        if invalid_comic_mask.any():
            invalid_indices = metadata.index[invalid_comic_mask].tolist()
            raise ValueError(f"Invalid comic_no values found at indices {invalid_indices[:10]}{'...' if len(invalid_indices) > 10 else ''}. "
                           f"Dummy metadata creation has been disabled. "
                           f"All metadata must contain valid comic_no values.")
        
        try:
            # Convert to numeric types in vectorized operations
            comic_int = metadata['comic_no'].astype(int)
            page_int = metadata['page_no'].astype(float).astype(int)  # Handle float page numbers
            panel_int = metadata['panel_no'].astype(int)
            
            # Create page strings with zero padding using vectorized string operations
            page_str = page_int.astype(str).str.zfill(3)
            
            # Create panel keys using vectorized string concatenation
            panel_keys = comic_int.astype(str) + '_' + page_str + '_' + panel_int.astype(str)
            
            print(f"Successfully created {len(panel_keys)} panel keys")
            return panel_keys.tolist()
            
        except (ValueError, TypeError) as e:
            # If vectorized approach fails, fall back to row-by-row for detailed error reporting
            print(f"Vectorized approach failed: {e}. Falling back to row-by-row for detailed error reporting...")
            
            panel_keys = []
            for i in tqdm(range(len(metadata)), desc="Creating panel keys (fallback)", unit="panel"):
                try:
                    comic_no = metadata['comic_no'].iloc[i]
                    page_no = metadata['page_no'].iloc[i]
                    panel_no = metadata['panel_no'].iloc[i]
                    
                    # Convert to standardized format
                    comic_int = int(comic_no)
                    page_str = str(int(float(page_no))).zfill(3)
                    panel_int = int(panel_no)
                    
                    panel_key = f"{comic_int}_{page_str}_{panel_int}"
                    panel_keys.append(panel_key)
                    
                except (ValueError, TypeError) as e:
                    raise ValueError(f"Error creating panel key at metadata index {i}: {e}. "
                                   f"comic_no='{metadata['comic_no'].iloc[i]}', "
                                   f"page_no='{metadata['page_no'].iloc[i]}', "
                                   f"panel_no='{metadata['panel_no'].iloc[i]}'. "
                                   f"All metadata must contain valid integer values.")
            
            return panel_keys
    
    @staticmethod
    def align_features_with_panels(feature_data: EnhancedFeatureData, panel_keys: List[str]) -> Tuple[EnhancedFeatureData, List[int]]:
        """Align feature data with panel keys, handling both single and multi-instance features"""
        
        # Create panel keys from feature metadata
        print(f"Creating panel keys for {feature_data.feature_category}/{feature_data.feature_type} features...")
        feature_keys = UnifiedFeatureAlignmentManager.create_panel_keys(feature_data.metadata)
        
        # Create mapping from keys to feature indices
        print(f"Creating key mapping for {len(feature_keys)} feature keys...")
        key_to_index: Dict[str, int] = {key: idx for idx, key in enumerate(feature_keys)}
        
        # Find matching indices
        print(f"Finding matching indices for {len(panel_keys)} panel keys...")
        
        # Try vectorized approach for better performance with large datasets
        if len(panel_keys) > 10000:  # Use vectorized approach for large datasets
            print("Using vectorized matching for large dataset...")
            
            # Check for duplicate feature keys first
            feature_keys_series = pd.Series(feature_keys)
            has_duplicates = feature_keys_series.duplicated().any()
            
            if has_duplicates:
                print(f"Warning: Found {feature_keys_series.duplicated().sum()} duplicate feature keys, falling back to dictionary approach...")
                # Fall back to dictionary approach for duplicates
                matching_indices = []
                for panel_key in tqdm(panel_keys, desc=f"Matching {feature_data.feature_category}/{feature_data.feature_type}", unit="panel"):
                    if panel_key in key_to_index:
                        matching_indices.append(key_to_index[panel_key])
                    else:
                        matching_indices.append(-1)  # Mark as missing
            else:
                # Use vectorized approach for unique keys
                try:
                    panel_keys_series = pd.Series(panel_keys)
                    
                    # Create a mapping from feature keys to indices (now safe since no duplicates)
                    feature_key_to_idx = pd.Series(range(len(feature_keys)), index=feature_keys)
                    
                    # Use pandas map for vectorized matching
                    matching_indices = panel_keys_series.map(feature_key_to_idx).fillna(-1).astype(int).tolist()
                    print(f"Vectorized matching completed successfully")
                    
                except Exception as e:
                    print(f"Vectorized matching failed: {e}, falling back to dictionary approach...")
                    # Fall back to dictionary approach
                    matching_indices = []
                    for panel_key in tqdm(panel_keys, desc=f"Matching {feature_data.feature_category}/{feature_data.feature_type}", unit="panel"):
                        if panel_key in key_to_index:
                            matching_indices.append(key_to_index[panel_key])
                        else:
                            matching_indices.append(-1)  # Mark as missing
        else:
            # Use original loop-based approach for smaller datasets
            matching_indices = []
            for panel_key in tqdm(panel_keys, desc=f"Matching {feature_data.feature_category}/{feature_data.feature_type}", unit="panel"):
                if panel_key in key_to_index:
                    matching_indices.append(key_to_index[panel_key])
                else:
                    matching_indices.append(-1)  # Mark as missing
        
        # Filter to only valid indices
        valid_indices: List[int] = [idx for idx in matching_indices if idx >= 0]
        
        if len(valid_indices) == 0:
            print(f"WARNING: No matching {feature_data.feature_category}/{feature_data.feature_type} features found for panels")
            return feature_data, matching_indices
        
        print(f"Subsetting {feature_data.feature_category}/{feature_data.feature_type} features to {len(valid_indices)} matching panels...")
        
        # Subset the feature data to matching panels based on instance type
        if feature_data.instance_type == InstanceType.SINGLE:
            # For single instance, features and masks are tensors
            features_tensor = feature_data.features
            masks_tensor = feature_data.padding_mask
            if isinstance(features_tensor, torch.Tensor) and isinstance(masks_tensor, torch.Tensor):
                aligned_features = features_tensor[valid_indices]
                aligned_masks = masks_tensor[valid_indices]
            else:
                raise TypeError("[Fancy] Features and masks must be tensors for SINGLE instance type")
        elif feature_data.instance_type == InstanceType.MULTI:
            # For multi instance, features and masks are lists of tensors
            features_list = feature_data.features
            masks_list = feature_data.padding_mask
            if isinstance(features_list, list) and isinstance(masks_list, list):
                aligned_features = [features_list[i] for i in tqdm(valid_indices, desc=f"Subsetting {feature_data.feature_type}", unit="panel")]
                aligned_masks = [masks_list[i] for i in valid_indices]
            else:
                raise TypeError("[Fancy] Features and masks must be lists for MULTI instance type")
        else:
            raise NotImplementedError(f"Instance type {feature_data.instance_type} not implemented")
        
        # Handle metadata alignment
        # I fear this might be THE PROBLEM: we have 5.6 M panels
        aligned_metadata: pd.DataFrame = feature_data.metadata.iloc[valid_indices]
        
        aligned_feature_data = EnhancedFeatureData(
            features=aligned_features,
            padding_mask=aligned_masks,
            metadata=aligned_metadata,
            feature_type=feature_data.feature_type,
            feature_category=feature_data.feature_category,
            instance_type=feature_data.instance_type,
            config_info=feature_data.config_info
        )
        
        return aligned_feature_data, matching_indices