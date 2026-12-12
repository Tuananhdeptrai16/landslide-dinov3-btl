"""Loss functions for imbalanced binary landslide segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation (logits shape: [B, 1, H, W] or [B, 2, H, W])."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 2:
            probs = torch.softmax(logits, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(logits.squeeze(1))

        targets_f = targets.float()
        dims = (1, 2)
        intersection = (probs * targets_f).sum(dim=dims)
        union = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1.0 - dice).mean()


class BinaryBCEWithLogits(nn.Module):
    """Binary Cross-Entropy supporting both [B, 1, H, W] and [B, 2, H, W] logits."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 2:
            bin_logits = logits[:, 1] - logits[:, 0]
        else:
            bin_logits = logits.squeeze(1)
        return F.binary_cross_entropy_with_logits(bin_logits, targets.float())


class DiceBCELoss(nn.Module):
    """Combined Dice + BCE Loss (default for R1-R5, R7)."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.bce = BinaryBCEWithLogits()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + self.bce_weight * self.bce(
            logits, targets
        )


class FocalLoss(nn.Module):
    """Binary Focal Loss for extreme foreground/background class imbalance."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 2:
            bin_logits = logits[:, 1] - logits[:, 0]
        else:
            bin_logits = logits.squeeze(1)

        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(bin_logits, targets_f, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class DiceFocalLoss(nn.Module):
    """Combined Dice + Focal Loss."""

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        alpha: float = 0.75,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice = DiceLoss()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + self.focal_weight * self.focal(
            logits, targets
        )


def build_loss(loss_name: str = "dice_bce") -> nn.Module:
    name = loss_name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "bce":
        return BinaryBCEWithLogits()
    if name == "dice":
        return DiceLoss()
    if name == "focal":
        return FocalLoss()
    if name == "dice_bce":
        return DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    if name == "dice_focal":
        return DiceFocalLoss(dice_weight=0.5, focal_weight=0.5)
    raise ValueError(f"Unsupported loss: {loss_name}")
