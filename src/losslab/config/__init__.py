"""Configuration module for losslab.

This module provides structured, validated configuration classes for all
components of the nanochat training pipeline, including model architecture,
training hyperparameters, data loading, and scaling law experiments.

All configuration classes use Pydantic v2 for runtime validation, type
checking, and serialization support.
"""

from losslab.config.model_config import ModelConfig
from losslab.config.training_config import TrainingConfig
from losslab.config.data_config import DataConfig
from losslab.config.scaling_config import ScalingConfig
from losslab.config.training_geometry import TrainingGeometry, resolve_training_geometry

__all__ = [
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "ScalingConfig",
    "TrainingGeometry",
    "resolve_training_geometry",
]
