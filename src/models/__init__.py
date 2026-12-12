"""Model factory for Landslide4Sense-2022 experiments."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .dinov3_seg import DINOv3SegmentationModel
from .unet_resnet import UNetResNet


def build_model(model_type: str, **kwargs: Any) -> nn.Module:
    mtype = model_type.lower()
    if mtype == "unet_resnet":
        return UNetResNet(**kwargs)
    if mtype == "dinov3":
        return DINOv3SegmentationModel(**kwargs)
    raise ValueError(f"Unknown model_type '{model_type}'. Choose 'unet_resnet' or 'dinov3'.")
