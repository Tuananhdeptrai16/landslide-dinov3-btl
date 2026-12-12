"""Baseline U-Net with ResNet Encoder for multi-band Landslide4Sense segmentation."""

from __future__ import annotations

from typing import List, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetResNet(nn.Module):
    """
    U-Net with a pretrained ResNet encoder (via timm).
    Accepts arbitrary input channels (e.g., 3, 12, or 14 bands).
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        in_channels: int = 14,
        num_classes: int = 2,
        pretrained: bool = True,
        decoder_channels: Tuple[int, int, int, int] = (256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.backbone_name = backbone_name

        # timm natively adapts ImageNet conv1 weights to arbitrary in_chans
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels,
        )
        enc_channels: List[int] = self.encoder.feature_info.channels()
        # ResNet features_only returns 5 stages: [c1, c2, c3, c4, c5]
        c1, c2, c3, c4, c5 = enc_channels
        d1, d2, d3, d4 = decoder_channels

        self.dec4 = DecoderStage(c5, c4, d1)
        self.dec3 = DecoderStage(d1, c3, d2)
        self.dec2 = DecoderStage(d2, c2, d3)
        self.dec1 = DecoderStage(d3, c1, d4)

        self.head = nn.Sequential(
            nn.Conv2d(d4, d4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d4),
            nn.ReLU(inplace=True),
            nn.Conv2d(d4, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[-2:]
        c1, c2, c3, c4, c5 = self.encoder(x)

        x = self.dec4(c5, c4)
        x = self.dec3(x, c3)
        x = self.dec2(x, c2)
        x = self.dec1(x, c1)

        logits = self.head(x)
        if logits.shape[-2:] != orig_size:
            logits = F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)
        return logits
