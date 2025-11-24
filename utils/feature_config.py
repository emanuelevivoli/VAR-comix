#!/usr/bin/env python3
"""
Feature configuration - defines what features we want to load
This is loaded from args/config and used by both the mapper and dataloader
"""

from typing import Dict, List, Any
from dataclasses import dataclass


@dataclass
class FeatureSpec:
    """Specification for a single feature type"""
    category: str           # "txt" or "img"
    model: str             # "bert", "t5", "clip", "dino"
    granularity: str       # "cls", "seq", "mean", "max", etc.
    hidden_dim: int        # Input dimension
    num_tokens: int        # Number of tokens this feature produces
    
    @property
    def feature_id(self) -> str:
        """Unique identifier for this feature"""
        return f"{self.category}.{self.model}_{self.granularity}"
    
    # todo: we have changed the naming for features: 
    # _txtcls.t5.npz -> .txtcls.t5.npz
    def get_tar_filename_pattern(self) -> str:
        """Get the expected filename pattern in tar files"""
        if self.category == "txt":
            if self.model == "t5":
                return f"_txtcls.{self.model}.npz"
            else:
                return f"_txt{self.granularity}.{self.model}.npz"
        elif self.category == "img":
            return f"_imgcls.{self.model}.npz"
        else:
            raise ValueError(f"Unknown category: {self.category}")


class FeatureConfig:
    """Configuration for all requested features"""
    
    def __init__(self, features_config: Dict[str, List[str]]):
        """
        Initialize from config dict like {"txt": ["bert_cls", "t5_mean"], "img": ["clip_hidden"]}
        """
        self.features_config = features_config
        self.feature_specs = self._create_feature_specs()
    
    def _create_feature_specs(self) -> Dict[str, FeatureSpec]:
        """Create FeatureSpec objects for all requested features"""
        specs = {}
        
        for category, feature_list in self.features_config.items():
            for feature_name in feature_list:
                spec = self._parse_feature_name(category, feature_name)
                specs[spec.feature_id] = spec
        
        return specs
    
    def _parse_feature_name(self, category: str, feature_name: str) -> FeatureSpec:
        """Parse feature name into FeatureSpec"""
        parts = feature_name.split('_')
        if len(parts) < 2:
            raise ValueError(f"Invalid feature name: {feature_name}")
        
        model, granularity = parts[0], parts[1]
        
        # Set dimensions and tokens based on model/granularity
        if category == "txt":
            if model == "bert":
                hidden_dim = 768
                num_tokens = 1 if granularity == "cls" else 25
            elif model == "t5":
                hidden_dim = 768
                num_tokens = 1  # Always aggregated
            elif model == "clip":
                hidden_dim = 1024
                num_tokens = 25 if granularity == "seq" else 1
            else:
                raise ValueError(f"Unknown textual model: {model}")
        
        elif category == "img":
            if model == "clip":
                # CLIP has different dimensions for different feature types
                if granularity == "projection":
                    hidden_dim = 1024  # CLIP projection features are 1024D
                elif granularity == "hidden":
                    hidden_dim = 1280  # CLIP hidden features are 1280D
                else:
                    raise ValueError(f"Unknown CLIP granularity: {granularity}")
                num_tokens = 1
            elif model == "dino":
                hidden_dim = 768  # DINO hidden features are 768D
                num_tokens = 1
            else:
                raise ValueError(f"Unknown visual model: {model}")
        
        else:
            raise ValueError(f"Unknown category: {category}")
        
        return FeatureSpec(
            category=category,
            model=model,
            granularity=granularity,
            hidden_dim=hidden_dim,
            num_tokens=num_tokens
        )
    
    def get_feature_specs(self) -> Dict[str, FeatureSpec]:
        """Get all feature specifications"""
        return self.feature_specs
    
    def get_feature_spec(self, feature_id: str) -> FeatureSpec:
        """Get a specific feature specification"""
        return self.feature_specs[feature_id]

    def get_feature_ids(self) -> List[str]:
        """Get all feature IDs"""
        return list(self.feature_specs.keys())
    
    def get_requested_features(self) -> Dict[str, List[str]]:
        """Get the original requested features config"""
        return self.features_config
    
    def get_total_tokens(self) -> int:
        """Get total number of tokens across all features"""
        return sum(spec.num_tokens for spec in self.feature_specs.values())