"""Feature activation maps and segmentation-adapted Grad-CAM."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.utils.visualization import normalize_for_display


@torch.no_grad()
def extract_feature_activation_maps(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_size: Tuple[int, int] = (256, 256),
) -> Dict[str, np.ndarray]:
    """Compute channel-averaged activation magnitude maps across model stages."""
    model.eval()
    if hasattr(model, "forward_with_intermediates"):
        out = model.forward_with_intermediates(input_tensor)
        feats: Dict[str, torch.Tensor] = out.get("features", {})  # type: ignore[assignment]
    else:
        return {}

    maps: Dict[str, np.ndarray] = {}
    for stage_name, feat_tensor in feats.items():
        # Mean absolute activation across channels for sample 0
        act = feat_tensor[0].detach().float().abs().mean(dim=0).cpu().numpy()
        lo, hi = float(act.min()), float(act.max())
        if hi - lo > 1e-8:
            act = (act - lo) / (hi - lo)
        else:
            act = np.zeros_like(act)
        act_up = cv2.resize(act, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
        maps[stage_name] = np.clip(act_up, 0.0, 1.0).astype(np.float32)
    return maps


def compute_segmentation_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_stage: str = "enc4",
    target_size: Tuple[int, int] = (256, 256),
) -> Dict[str, object]:
    """Compute segmentation Grad-CAM for a target spatial feature stage.

    Objective:
        Sum predicted foreground logits inside the predicted positive tumor region
        (or sum of positive logits / global logits if predicted mask is empty),
        backpropagate to the chosen spatial feature map, global-average-pool the
        spatial gradients to weight feature channels, and apply ReLU.
    """
    model.eval()
    inp = input_tensor.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)

    if not hasattr(model, "forward_with_intermediates"):
        return {"available": False, "cam": None, "stage": target_stage}

    out = model.forward_with_intermediates(inp)
    logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
    features: Dict[str, torch.Tensor] = out["features"]  # type: ignore[assignment]

    if target_stage not in features:
        fallback = "bottleneck" if "bottleneck" in features else list(features.keys())[-1]
        target_stage = fallback

    target_feat = features[target_stage]
    target_feat.retain_grad()

    probs = torch.sigmoid(logits)
    fg_mask = (probs >= 0.5).float()
    if fg_mask.sum() > 0:
        score = (logits * fg_mask).sum()
    else:
        score = logits.max()

    score.backward()

    if target_feat.grad is None:
        return {"available": False, "cam": None, "stage": target_stage}

    grads = target_feat.grad[0]  # (C, H_f, W_f)
    acts = target_feat[0].detach()
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()

    lo, hi = float(cam.min()), float(cam.max())
    if hi - lo > 1e-8:
        cam = (cam - lo) / (hi - lo)
    else:
        cam = np.zeros_like(cam)

    cam_up = cv2.resize(cam, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
    return {
        "available": True,
        "cam": np.clip(cam_up, 0.0, 1.0).astype(np.float32),
        "stage": target_stage,
        "note": (
            f"Segmentation Grad-CAM at '{target_stage}': highlights spatial regions whose "
            "activations positively contributed to foreground tumor logits."
        ),
    }


def render_feature_grid(
    image: np.ndarray,
    feature_maps: Dict[str, np.ndarray],
    max_stages: int = 6,
) -> np.ndarray:
    """Render a horizontal strip of normalized stage activation maps as an RGB figure array."""
    items = list(feature_maps.items())[:max_stages]
    if not items:
        return normalize_for_display(image)

    fig, axes = plt.subplots(1, len(items), figsize=(3.0 * len(items), 3.1), dpi=130)
    if len(items) == 1:
        axes = [axes]
    cmap = plt.get_cmap("viridis")

    base = normalize_for_display(image).astype(np.float32) / 255.0
    for ax, (name, fmap) in zip(axes, items):
        heat = cmap(np.clip(fmap, 0.0, 1.0))[..., :3]
        blend = np.clip(0.45 * base + 0.55 * heat, 0.0, 1.0)
        ax.imshow(blend)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return buf
