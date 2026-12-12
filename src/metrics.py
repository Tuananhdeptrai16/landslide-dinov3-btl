"""Segmentation evaluation metrics for Landslide4Sense-2022."""

from __future__ import annotations

from typing import Dict

import torch


class BinarySegmentationMeter:
    """Accumulates TP, FP, FN, TN over an entire validation/test epoch."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        if logits.shape[1] == 2:
            probs = torch.softmax(logits, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(logits.squeeze(1))

        preds = (probs >= self.threshold).long()
        targets = targets.long()

        self.tp += int(((preds == 1) & (targets == 1)).sum().item())
        self.fp += int(((preds == 1) & (targets == 0)).sum().item())
        self.fn += int(((preds == 0) & (targets == 1)).sum().item())
        self.tn += int(((preds == 0) & (targets == 0)).sum().item())

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)

        iou_landslide = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_background = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = 0.5 * (iou_landslide + iou_background)
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)

        return {
            "f1": float(f1),
            "iou_landslide": float(iou_landslide),
            "miou": float(miou),
            "precision": float(precision),
            "recall": float(recall),
            "accuracy": float(accuracy),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn),
        }
