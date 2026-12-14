"""NeuroFusion: Custom Hybrid CNN-Transformer with Multi-Scale Gated Fusion."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import (
    CrossScaleGatedFusion,
    ResidualSEBlock,
    TransformerEncoderBlock,
    interpolate_positional_embedding,
)


class _NeuroDecoderBlock(nn.Module):
    """Progressive upsampling decoder with ResidualSE refinement."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.refine = ResidualSEBlock(out_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat([skip, x], dim=1))


class NeuroFusion(nn.Module):
    """Custom Hybrid CNN-Transformer Architecture for Brain Tumor Segmentation.

    Design Rationale:
        1. CNN Feature Extraction (ResidualSEBlock):
           Residual double-conv blocks with Squeeze-and-Excitation recalibration extract
           sharp tumor boundaries and weight informative MRI sequences (e.g. FLAIR).
        2. Global Transformer Context (TransformerEncoderBlock):
           Encodes bottleneck tokens (16x16 = 256 tokens for 256x256 MRI) via multi-head
           self-attention to capture long-range anatomical symmetry and context.
        3. Multi-Scale Gated Feature Fusion (CrossScaleGatedFusion):
           Unlike bottleneck-only hybrids, NeuroFusion injects the Transformer's global
           contextual representation into higher-resolution skip features (enc3 at 64x64
           and enc4 at 32x32) via learned spatial-channel gating before decoding.
        4. Progressive Segmentation Decoder (_NeuroDecoderBlock):
           Bilinear upsampling + convolution avoids checkerboard artifacts while ResidualSE
           blocks refine multi-scale tumor boundaries down to full resolution.

    Ablation Control:
        - use_transformer=False, use_multiscale_fusion=False -> CNN-only baseline
        - use_transformer=True,  use_multiscale_fusion=False -> CNN + Bottleneck Transformer
        - use_transformer=True,  use_multiscale_fusion=True  -> Full NeuroFusion
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        image_size: int = 256,
        encoder_channels: Sequence[int] = (32, 64, 128, 256),
        transformer_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        use_transformer: bool = True,
        use_multiscale_fusion: bool = True,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("NeuroFusion expects 4 encoder stages.")
        if use_multiscale_fusion and not use_transformer:
            raise ValueError("use_multiscale_fusion=True requires use_transformer=True.")

        c1, c2, c3, c4 = encoder_channels
        self.use_transformer = use_transformer
        self.use_multiscale_fusion = use_multiscale_fusion
        self.base_grid = (image_size // 16, image_size // 16)
        num_tokens = self.base_grid[0] * self.base_grid[1]

        # A. Multi-stage Residual-SE CNN Encoder
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = ResidualSEBlock(in_channels, c1)
        self.enc2 = ResidualSEBlock(c1, c2)
        self.enc3 = ResidualSEBlock(c2, c3, dropout=dropout * 0.5)
        self.enc4 = ResidualSEBlock(c3, c4, dropout=dropout * 0.5)
        self.cnn_bottleneck = ResidualSEBlock(c4, transformer_dim, dropout=dropout)

        # B. Transformer Bottleneck (when enabled)
        if self.use_transformer:
            self.token_proj = nn.Conv2d(transformer_dim, transformer_dim, kernel_size=1)
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, transformer_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.pos_drop = nn.Dropout(dropout)
            self.transformer_blocks = nn.ModuleList(
                [
                    TransformerEncoderBlock(
                        embed_dim=transformer_dim,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.transformer_norm = nn.LayerNorm(transformer_dim)
            self.global_proj = nn.Sequential(
                nn.Conv2d(transformer_dim, transformer_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(transformer_dim),
                nn.GELU(),
            )
            # Bottleneck residual fusion between local CNN bottleneck and global Transformer
            self.bottleneck_fusion = CrossScaleGatedFusion(
                local_channels=transformer_dim,
                global_channels=transformer_dim,
                out_channels=transformer_dim,
            )

        # C. Multi-Scale CNN-Transformer Skip Fusion (when enabled)
        if self.use_multiscale_fusion:
            self.fusion_s4 = CrossScaleGatedFusion(
                local_channels=c4,
                global_channels=transformer_dim,
                out_channels=c4,
            )
            self.fusion_s3 = CrossScaleGatedFusion(
                local_channels=c3,
                global_channels=transformer_dim,
                out_channels=c3,
            )

        # D. Progressive Segmentation Decoder
        self.dec4 = _NeuroDecoderBlock(transformer_dim, c4, c4, dropout=dropout * 0.5)
        self.dec3 = _NeuroDecoderBlock(c4, c3, c3, dropout=dropout * 0.5)
        self.dec2 = _NeuroDecoderBlock(c3, c2, c2)
        self.dec1 = _NeuroDecoderBlock(c2, c1, c1)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, num_classes, kernel_size=1),
        )

    def forward_with_intermediates(
        self, x: torch.Tensor, capture_attention: bool = False
    ) -> Dict[str, object]:
        # A. Multi-scale CNN encoding
        e1 = self.enc1(x)                   # (B, 32,  256, 256)
        e2 = self.enc2(self.pool(e1))       # (B, 64,  128, 128)
        e3 = self.enc3(self.pool(e2))       # (B, 128, 64,  64)
        e4 = self.enc4(self.pool(e3))       # (B, 256, 32,  32)
        b_local = self.cnn_bottleneck(self.pool(e4))  # (B, 256, 16, 16)

        attention_maps: List[torch.Tensor] = []
        h_b, w_b = b_local.shape[-2:]

        if self.use_transformer:
            # B. Global Transformer Context
            bsz, dim, _, _ = b_local.shape
            tokens = self.token_proj(b_local).flatten(2).transpose(1, 2)
            pos = interpolate_positional_embedding(self.pos_embed, self.base_grid, (h_b, w_b))
            tokens = self.pos_drop(tokens + pos)

            for block in self.transformer_blocks:
                tokens, attn = block(tokens, need_weights=capture_attention)
                if capture_attention and attn is not None:
                    attention_maps.append(attn)

            tokens = self.transformer_norm(tokens)
            g_map = self.global_proj(tokens.transpose(1, 2).reshape(bsz, dim, h_b, w_b))
            b_fused = self.bottleneck_fusion(b_local, g_map)
        else:
            g_map = b_local
            b_fused = b_local

        # C. Multi-scale skip fusion
        if self.use_multiscale_fusion:
            skip4 = self.fusion_s4(e4, g_map)
            skip3 = self.fusion_s3(e3, g_map)
        else:
            skip4 = e4
            skip3 = e3

        # D. Decoder
        d4 = self.dec4(b_fused, skip4)
        d3 = self.dec3(d4, skip3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        logits = self.head(d1)

        return {
            "logits": logits,
            "features": {
                "enc1": e1,
                "enc2": e2,
                "enc3": e3,
                "enc4": e4,
                "cnn_bottleneck": b_local,
                "global_context": g_map,
                "bottleneck_fused": b_fused,
                "skip4_fused": skip4,
                "skip3_fused": skip3,
                "dec1": d1,
            },
            "attention_maps": attention_maps,
            "bottleneck_grid": (h_b, w_b),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_intermediates(x, capture_attention=False)["logits"]  # type: ignore[return-value]
