"""Model factory for Landslide4Sense-2022 experiments (R1–R9 & R3')."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .dinov3_seg import DINOv3SegmentationModel, MSOnlySegmentationModel
from .unet_resnet import UNetResNet


def build_model(model_type: str, **kwargs: Any) -> nn.Module:
    mtype = model_type.lower()
    if mtype == "unet_resnet":
        return UNetResNet(**kwargs)
    if mtype == "dinov3":
        return DINOv3SegmentationModel(**kwargs)
    if mtype == "ms_only":
        return MSOnlySegmentationModel(**kwargs)
    raise ValueError(
        f"Unknown model_type '{model_type}'. Choose 'unet_resnet', 'dinov3', or 'ms_only'."
    )
