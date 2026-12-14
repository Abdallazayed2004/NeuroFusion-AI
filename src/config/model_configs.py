"""Model architecture hyperparameter presets and ablation variants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ModelConfig:
    """Configuration for a segmentation model architecture."""

    name: str
    display_name: str
    architecture_type: str
    in_channels: int = 3
    num_classes: int = 1
    image_size: int = 256
    base_channels: int = 32
    encoder_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    bottleneck_channels: int = 512
    transformer_dim: int = 256
    transformer_heads: int = 8
    transformer_layers: int = 4
    transformer_mlp_ratio: float = 2.0
    dropout: float = 0.1
    bilinear: bool = False
    use_transformer: bool = True
    use_multiscale_fusion: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


MODEL_REGISTRY_CONFIGS: Dict[str, ModelConfig] = {
    "unet": ModelConfig(
        name="unet",
        display_name="U-Net (CNN Baseline)",
        architecture_type="cnn_baseline",
        base_channels=32,
        encoder_channels=[32, 64, 128, 256],
        bottleneck_channels=512,
        bilinear=False,
        use_transformer=False,
        use_multiscale_fusion=False,
    ),
    "transunet": ModelConfig(
        name="transunet",
        display_name="TransUNet-Inspired (CNN + Bottleneck Transformer)",
        architecture_type="cnn_transformer_bottleneck",
        base_channels=32,
        encoder_channels=[32, 64, 128, 256],
        bottleneck_channels=256,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=4,
        transformer_mlp_ratio=2.0,
        dropout=0.1,
        use_transformer=True,
        use_multiscale_fusion=False,
    ),
    "neurofusion": ModelConfig(
        name="neurofusion",
        display_name="NeuroFusion (Hybrid CNN + Multi-Scale Transformer Fusion)",
        architecture_type="hybrid_multiscale_cnn_transformer",
        base_channels=32,
        encoder_channels=[32, 64, 128, 256],
        bottleneck_channels=256,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=4,
        transformer_mlp_ratio=2.0,
        dropout=0.1,
        use_transformer=True,
        use_multiscale_fusion=True,
    ),
    # Ablation variants on the exact NeuroFusion backbone
    "neurofusion_cnn_only": ModelConfig(
        name="neurofusion_cnn_only",
        display_name="NeuroFusion Ablation 1: CNN-Only (Residual SE Backbone)",
        architecture_type="ablation_cnn_only",
        base_channels=32,
        encoder_channels=[32, 64, 128, 256],
        bottleneck_channels=256,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=0,
        dropout=0.1,
        use_transformer=False,
        use_multiscale_fusion=False,
    ),
    "neurofusion_no_multiscale": ModelConfig(
        name="neurofusion_no_multiscale",
        display_name="NeuroFusion Ablation 2: CNN + Bottleneck Transformer (No Multi-Scale Fusion)",
        architecture_type="ablation_cnn_transformer_no_fusion",
        base_channels=32,
        encoder_channels=[32, 64, 128, 256],
        bottleneck_channels=256,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=4,
        transformer_mlp_ratio=2.0,
        dropout=0.1,
        use_transformer=True,
        use_multiscale_fusion=False,
    ),
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    k: v.display_name for k, v in MODEL_REGISTRY_CONFIGS.items()
}


def get_model_config(name: str, **overrides: Any) -> ModelConfig:
    """Return a copy of a preset ModelConfig with optional field overrides."""
    key = name.lower().strip()
    if key not in MODEL_REGISTRY_CONFIGS:
        raise ValueError(
            f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY_CONFIGS.keys())}"
        )
    base = MODEL_REGISTRY_CONFIGS[key]
    data = {
        "name": base.name,
        "display_name": base.display_name,
        "architecture_type": base.architecture_type,
        "in_channels": base.in_channels,
        "num_classes": base.num_classes,
        "image_size": base.image_size,
        "base_channels": base.base_channels,
        "encoder_channels": list(base.encoder_channels),
        "bottleneck_channels": base.bottleneck_channels,
        "transformer_dim": base.transformer_dim,
        "transformer_heads": base.transformer_heads,
        "transformer_layers": base.transformer_layers,
        "transformer_mlp_ratio": base.transformer_mlp_ratio,
        "dropout": base.dropout,
        "bilinear": base.bilinear,
        "use_transformer": base.use_transformer,
        "use_multiscale_fusion": base.use_multiscale_fusion,
        "extra": dict(base.extra),
    }
    for k, v in overrides.items():
        if hasattr(base, k) and v is not None:
            data[k] = v
    return ModelConfig(**data)
