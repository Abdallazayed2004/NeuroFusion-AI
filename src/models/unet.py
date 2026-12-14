"""Standard 2D U-Net CNN baseline (Ronneberger et al., 2015)."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import DoubleConv


class _UpBlock(nn.Module):
    """Upsample decoder stage with skip-connection concatenation and DoubleConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, bilinear: bool = False) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.conv = DoubleConv(in_channels + skip_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv((in_channels // 2) + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """4-stage 2D U-Net for binary brain tumor segmentation.

    Reference:
        Ronneberger, O., Fischer, P., & Brox, T. (2015).
        U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        encoder_channels: Sequence[int] = (32, 64, 128, 256),
        bottleneck_channels: int = 512,
        bilinear: bool = False,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("UNet expects exactly 4 encoder channel stages.")

        c1, c2, c3, c4 = encoder_channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)

        # Bottleneck
        self.bottleneck = DoubleConv(c4, bottleneck_channels)

        # Decoder
        self.up4 = _UpBlock(bottleneck_channels, c4, c4, bilinear=bilinear)
        self.up3 = _UpBlock(c4, c3, c3, bilinear=bilinear)
        self.up2 = _UpBlock(c3, c2, c2, bilinear=bilinear)
        self.up1 = _UpBlock(c2, c1, c1, bilinear=bilinear)

        # 1x1 binary segmentation head (logits)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward_with_intermediates(self, x: torch.Tensor) -> Dict[str, object]:
        """Forward pass returning logits and intermediate encoder/decoder activations."""
        e1 = self.enc1(x)              # (B, c1, H,   W)
        e2 = self.enc2(self.pool(e1))  # (B, c2, H/2, W/2)
        e3 = self.enc3(self.pool(e2))  # (B, c3, H/4, W/4)
        e4 = self.enc4(self.pool(e3))  # (B, c4, H/8, W/8)
        b = self.bottleneck(self.pool(e4))  # (B, C_bot, H/16, W/16)

        d4 = self.up4(b, e4)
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
                "bottleneck": b,
                "dec1": d1,
            },
            "attention_maps": [],
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_intermediates(x)["logits"]  # type: ignore[return-value]
