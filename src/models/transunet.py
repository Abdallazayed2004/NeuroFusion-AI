"""Lightweight 2D TransUNet-inspired CNN-Transformer segmentation architecture.

Reference:
    Inspired by Chen et al. (2021), "TransUNet: Transformers Make Strong Encoders
    for Medical Image Segmentation" (arXiv:2102.04306).

Note on Scope:
    This is a lightweight 2D TransUNet-inspired implementation tailored for training
    from scratch on 256x256 brain MRI slices within modest GPU budgets (Colab / 6GB GPU),
    rather than an exact reproduction of the ImageNet-pretrained R50-ViT-B/16 model.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import (
    DoubleConv,
    TransformerEncoderBlock,
    interpolate_positional_embedding,
)


class _DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv((in_channels // 2) + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class TransUNet(nn.Module):
    """TransUNet-inspired CNN-Transformer hybrid with bottleneck self-attention.

    Tensor Dimensions for default 256x256 input (B = batch size):
        Input:            (B, 3,   256, 256)
        enc1:             (B, 32,  256, 256)
        enc2:             (B, 64,  128, 128)
        enc3:             (B, 128, 64,  64)
        enc4:             (B, 256, 32,  32)
        cnn_bottleneck:   (B, 256, 16,  16)
        tokens:           (B, 256, d_model=256)  [16*16 = 256 spatial tokens]
        transformer_out:  (B, 256, d_model=256)
        reshaped_map:     (B, 256, 16,  16)
        dec4 -> dec1:     (B, 256, 32, 32) -> ... -> (B, 32, 256, 256)
        output_logits:    (B, 1,   256, 256)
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
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("TransUNet expects 4 CNN encoder stages.")
        c1, c2, c3, c4 = encoder_channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.base_grid = (image_size // 16, image_size // 16)
        num_tokens = self.base_grid[0] * self.base_grid[1]

        # 1. CNN Encoder for multi-scale local feature extraction
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.cnn_bottleneck = DoubleConv(c4, transformer_dim)

        # 2. Spatial Tokenization + Learnable Positional Embeddings
        self.token_proj = nn.Conv2d(transformer_dim, transformer_dim, kernel_size=1)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, transformer_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        # 3. Transformer Encoder Stack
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

        # 4. Spatial Reconstruction Projection
        self.reconstruct_proj = nn.Sequential(
            nn.Conv2d(transformer_dim, transformer_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(transformer_dim),
            nn.ReLU(inplace=True),
        )

        # 5. U-Net Decoder with CNN Skip Connections
        self.up4 = _DecoderStage(transformer_dim, c4, c4)
        self.up3 = _DecoderStage(c4, c3, c3)
        self.up2 = _DecoderStage(c3, c2, c2)
        self.up1 = _DecoderStage(c2, c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward_with_intermediates(
        self, x: torch.Tensor, capture_attention: bool = False
    ) -> Dict[str, object]:
        # CNN Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b_cnn = self.cnn_bottleneck(self.pool(e4))

        # Flatten spatial map -> tokens (B, H_b*W_b, D)
        b_proj = self.token_proj(b_cnn)
        bsz, dim, h_b, w_b = b_proj.shape
        tokens = b_proj.flatten(2).transpose(1, 2)

        pos = interpolate_positional_embedding(self.pos_embed, self.base_grid, (h_b, w_b))
        tokens = self.pos_drop(tokens + pos)

        attention_maps: List[torch.Tensor] = []
        for block in self.transformer_blocks:
            tokens, attn = block(tokens, need_weights=capture_attention)
            if capture_attention and attn is not None:
                attention_maps.append(attn)

        tokens = self.transformer_norm(tokens)

        # Reconstruct 2D spatial feature map (B, D, H_b, W_b)
        spatial_global = tokens.transpose(1, 2).reshape(bsz, dim, h_b, w_b)
        b_trans = self.reconstruct_proj(spatial_global)

        # Decoder with CNN skip connections
        d4 = self.up4(b_trans, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        logits = self.head(d1)

        return {
            "logits": logits,
            "features": {
                "enc1": e1,
                "enc2": e2,
                "enc3": e3,
                "enc4": e4,
                "cnn_bottleneck": b_cnn,
                "transformer_bottleneck": b_trans,
                "dec1": d1,
            },
            "attention_maps": attention_maps,
            "bottleneck_grid": (h_b, w_b),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_intermediates(x, capture_attention=False)["logits"]  # type: ignore[return-value]
