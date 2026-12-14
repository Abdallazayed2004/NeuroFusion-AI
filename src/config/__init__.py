"""Configuration dataclasses and model presets for NeuroFusion AI."""

from src.config.config import (
    ArtifactConfig,
    DataConfig,
    EvaluationConfig,
    HostingConfig,
    ProjectConfig,
    TrackingConfig,
    TrainingConfig,
    get_project_root,
    load_config,
)
from src.config.model_configs import (
    MODEL_DISPLAY_NAMES,
    MODEL_REGISTRY_CONFIGS,
    ModelConfig,
    get_model_config,
)

__all__ = [
    "ArtifactConfig",
    "DataConfig",
    "EvaluationConfig",
    "HostingConfig",
    "ModelConfig",
    "MODEL_DISPLAY_NAMES",
    "MODEL_REGISTRY_CONFIGS",
    "ProjectConfig",
    "TrackingConfig",
    "TrainingConfig",
    "get_model_config",
    "get_project_root",
    "load_config",
]
