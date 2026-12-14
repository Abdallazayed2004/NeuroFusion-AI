"""Explainable AI modules for CNN-Transformer segmentation interpretability."""

from src.explainability.attention_visualization import (
    compute_attention_rollout,
    extract_transformer_attention_maps,
    render_attention_overlay,
)
from src.explainability.feature_visualization import (
    compute_segmentation_gradcam,
    extract_feature_activation_maps,
    render_feature_grid,
)

__all__ = [
    "compute_attention_rollout",
    "compute_segmentation_gradcam",
    "extract_feature_activation_maps",
    "extract_transformer_attention_maps",
    "render_attention_overlay",
    "render_feature_grid",
]
