"""Model factory, parameter counting, and model summary utilities."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.config.model_configs import ModelConfig, get_model_config
from src.models.neurofusion import NeuroFusion
from src.models.transunet import TransUNet
from src.models.unet import UNet


def build_model(model_name_or_cfg: str | ModelConfig, **overrides: Any) -> nn.Module:
    """Instantiate one of the segmentation models or ablation variants."""
    if isinstance(model_name_or_cfg, ModelConfig):
        cfg = model_name_or_cfg
    else:
        cfg = get_model_config(model_name_or_cfg, **overrides)

    key = cfg.name.lower().strip()
    if key == "unet":
        return UNet(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            encoder_channels=cfg.encoder_channels,
            bottleneck_channels=cfg.bottleneck_channels,
            bilinear=cfg.bilinear,
        )
    if key == "transunet":
        return TransUNet(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            image_size=cfg.image_size,
            encoder_channels=cfg.encoder_channels,
            transformer_dim=cfg.transformer_dim,
            num_heads=cfg.transformer_heads,
            num_layers=cfg.transformer_layers,
            mlp_ratio=cfg.transformer_mlp_ratio,
            dropout=cfg.dropout,
        )
    if key in ("neurofusion", "neurofusion_cnn_only", "neurofusion_no_multiscale"):
        return NeuroFusion(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            image_size=cfg.image_size,
            encoder_channels=cfg.encoder_channels,
            transformer_dim=cfg.transformer_dim,
            num_heads=cfg.transformer_heads,
            num_layers=cfg.transformer_layers,
            mlp_ratio=cfg.transformer_mlp_ratio,
            dropout=cfg.dropout,
            use_transformer=cfg.use_transformer,
            use_multiscale_fusion=cfg.use_multiscale_fusion,
        )
    raise ValueError(f"Unsupported model name: {cfg.name}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def get_model_summary(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Compute parameter counts, tensor shapes, and parameter memory footprint."""
    model_device = torch.device(device)
    was_training = model.training
    model.eval()
    x = torch.zeros(input_shape, dtype=torch.float32, device=model_device)
    with torch.no_grad():
        out = model.to(model_device)(x)
    if was_training:
        model.train()

    counts = count_parameters(model)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "model_class": model.__class__.__name__,
        "input_shape": list(input_shape),
        "output_shape": list(out.shape),
        "total_params": counts["total_params"],
        "trainable_params": counts["trainable_params"],
        "non_trainable_params": counts["total_params"] - counts["trainable_params"],
        "estimated_size_mb": round((param_bytes + buffer_bytes) / (1024**2), 3),
    }
