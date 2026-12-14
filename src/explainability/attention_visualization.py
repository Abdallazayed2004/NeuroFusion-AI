"""Transformer self-attention extraction and Attention Rollout visualization.

Disclaimer:
    Attention maps highlight token-to-token weighting inside the network bottleneck.
    They are an interpretability aid for model behavior and MUST NOT be treated as
    clinical or radiological proof of diagnostic reasoning.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.utils.visualization import normalize_for_display


def compute_attention_rollout(
    attention_maps: List[torch.Tensor],
    grid_size: Tuple[int, int],
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """Compute Attention Rollout (Abnar & Zuidema, 2020) across Transformer layers.

    Each element in `attention_maps` has shape (B, num_heads, N, N) where N = H_b * W_b.
    We average over heads, add residual identity (0.5 * A + 0.5 * I), row-normalize,
    and multiply across layers to estimate effective information flow across spatial tokens.
    """
    if not attention_maps:
        return np.zeros(grid_size, dtype=np.float32)

    n_tokens = attention_maps[0].shape[-1]
    eye = torch.eye(n_tokens, device=attention_maps[0].device, dtype=torch.float32)
    rollout = eye.unsqueeze(0)  # (1, N, N)

    for attn in attention_maps:
        # Mean across heads for sample 0 -> (N, N)
        a_mean = attn[0].float().mean(dim=0)
        if discard_ratio > 0.0:
            flat = a_mean.flatten()
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                thresh = torch.kthvalue(flat, k).values
                a_mean = torch.where(a_mean < thresh, torch.zeros_like(a_mean), a_mean)

        a_res = 0.5 * a_mean + 0.5 * eye
        a_res = a_res / (a_res.sum(dim=-1, keepdim=True) + 1e-8)
        rollout = torch.matmul(a_res, rollout[0]).unsqueeze(0)

    # Importance of each spatial token as a key (column sum of rollout matrix)
    token_importance = rollout[0].mean(dim=0)
    h_b, w_b = grid_size
    spatial = token_importance.reshape(h_b, w_b).detach().cpu().numpy()
    lo, hi = float(spatial.min()), float(spatial.max())
    if hi - lo > 1e-8:
        spatial = (spatial - lo) / (hi - lo)
    else:
        spatial = np.zeros_like(spatial)
    return spatial.astype(np.float32)


@torch.no_grad()
def extract_transformer_attention_maps(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_size: Tuple[int, int] = (256, 256),
) -> Dict[str, object]:
    """Run forward_with_intermediates and compute rollout + last-layer attention maps."""
    model.eval()
    if not hasattr(model, "forward_with_intermediates"):
        return {
            "has_attention": False,
            "rollout_map": None,
            "last_layer_map": None,
            "per_layer_maps": [],
            "note": "Selected architecture does not contain Transformer self-attention layers.",
        }

    try:
        out = model.forward_with_intermediates(input_tensor, capture_attention=True)
    except TypeError:
        out = model.forward_with_intermediates(input_tensor)

    attn_maps: List[torch.Tensor] = out.get("attention_maps", [])  # type: ignore[assignment]
    if not attn_maps:
        return {
            "has_attention": False,
            "rollout_map": None,
            "last_layer_map": None,
            "per_layer_maps": [],
            "note": "No Transformer attention layers active in this configuration.",
        }

    grid_size = out.get("bottleneck_grid", (16, 16))  # type: ignore[assignment]
    rollout_small = compute_attention_rollout(attn_maps, grid_size=grid_size)
    rollout_up = cv2.resize(
        rollout_small,
        (target_size[1], target_size[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    rollout_up = np.clip(rollout_up, 0.0, 1.0)

    # Also compute last-layer column-mean attention map
    last_attn = attn_maps[-1][0].float().mean(dim=0).mean(dim=0)
    last_small = last_attn.reshape(grid_size).detach().cpu().numpy()
    lo, hi = float(last_small.min()), float(last_small.max())
    if hi - lo > 1e-8:
        last_small = (last_small - lo) / (hi - lo)
    last_up = np.clip(
        cv2.resize(last_small, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC),
        0.0,
        1.0,
    )

    per_layer = []
    for layer_idx, a in enumerate(attn_maps):
        m = a[0].float().mean(dim=0).mean(dim=0).reshape(grid_size).detach().cpu().numpy()
        mlo, mhi = float(m.min()), float(m.max())
        m_norm = (m - mlo) / (mhi - mlo + 1e-8)
        per_layer.append(
            {
                "layer": layer_idx + 1,
                "map": np.clip(
                    cv2.resize(m_norm, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC),
                    0.0,
                    1.0,
                ),
            }
        )

    return {
        "has_attention": True,
        "rollout_map": rollout_up.astype(np.float32),
        "last_layer_map": last_up.astype(np.float32),
        "per_layer_maps": per_layer,
        "num_layers": len(attn_maps),
        "num_heads": int(attn_maps[0].shape[1]),
        "note": (
            "Attention rollout aggregates self-attention weights across all Transformer "
            "encoder layers with residual identity connections."
        ),
    }


def render_attention_overlay(
    image: np.ndarray,
    attention_map: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a normalized [0, 1] attention map onto the input MRI slice."""
    base = normalize_for_display(image).astype(np.float32) / 255.0
    attn = np.clip(np.asarray(attention_map, dtype=np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(colormap)
    heat = cmap(attn)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heat
    return (np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)
