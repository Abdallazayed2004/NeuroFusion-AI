"""Reusable CNN, Attention, Transformer, and Fusion building blocks."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Standard U-Net two-layer 3x3 convolution block with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None) -> None:
        super().__init__()
        mid = mid_channels or out_channels
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SqueezeExcitation(nn.Module):
    """Channel attention (Hu et al., 2018) to weight informative MRI contrast channels."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class ResidualSEBlock(nn.Module):
    """Residual convolutional block with Squeeze-and-Excitation channel recalibration."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder block using PyTorch MultiheadAttention.

    Explicitly returns per-head self-attention weights (B, num_heads, N, N) so
    explainability modules can perform attention rollout and spatial focus mapping.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_path = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(
            normed,
            normed,
            normed,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = x + self.drop_path(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class CrossScaleGatedFusion(nn.Module):
    """Fuses CNN local skip features with upsampled Transformer global context.

    Both local (CNN) and global (Transformer) feature maps are projected to a shared
    channel dimension, normalized, and combined via a learned spatial-channel gate:
        gate = sigmoid(W_g([F_local_proj, F_global_up]))
        F_fused = Conv(F_local_proj + gate * F_global_up)
    """

    def __init__(self, local_channels: int, global_channels: int, out_channels: int) -> None:
        super().__init__()
        self.local_proj = nn.Sequential(
            nn.Conv2d(local_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.global_proj = nn.Sequential(
            nn.Conv2d(global_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, local_feat: torch.Tensor, global_feat: torch.Tensor) -> torch.Tensor:
        l_proj = self.local_proj(local_feat)
        g_up = F.interpolate(
            global_feat,
            size=local_feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        g_proj = self.global_proj(g_up)
        gate_map = self.gate(torch.cat([l_proj, g_proj], dim=1))
        fused = l_proj + gate_map * g_proj
        return self.refine(fused)


def interpolate_positional_embedding(
    pos_embed: torch.Tensor,
    base_grid: Tuple[int, int],
    target_grid: Tuple[int, int],
) -> torch.Tensor:
    """Bilinearly interpolate a flattened 2D positional embedding if spatial size changes."""
    if base_grid == target_grid:
        return pos_embed
    b, n, c = pos_embed.shape
    bh, bw = base_grid
    th, tw = target_grid
    if n != bh * bw:
        raise ValueError(f"Positional embedding length {n} does not match {bh}x{bw}.")
    grid = pos_embed.transpose(1, 2).reshape(b, c, bh, bw)
    grid = F.interpolate(grid, size=(th, tw), mode="bilinear", align_corners=False)
    return grid.flatten(2).transpose(1, 2)
