#!/usr/bin/env python3
"""
Standalone Evaluation Script for Landslide4Sense-2022 (Runs R1–R7).

Reproduces validation metrics (or evaluates a labeled test split) directly from
any trained `best.pth` checkpoint using threshold=0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import Landslide4SenseDataset, create_train_val_split, resolve_band_indices
from src.metrics import BinarySegmentationMeter
from src.models import build_model


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained best.pth checkpoint on Val or Test split")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to outputs/<run>/best.pth")
    p.add_argument("--img_dir", type=str, required=True, help="Path to img directory (e.g., TrainData/img)")
    p.add_argument("--mask_dir", type=str, required=True, help="Path to mask directory (e.g., TrainData/mask)")
    p.add_argument("--stats_path", type=str, default=None, help="Path to train_stats.json")
    p.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "all"],
        help="'val' reproduces the exact train/val split from checkpoint; 'all' evaluates every file in img_dir/mask_dir (e.g., labeled test set).",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--output", type=str, default=None, help="Optional path to save eval_metrics.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    if args.split == "val":
        _, eval_pairs = create_train_val_split(
            args.img_dir, args.mask_dir, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
        )
    else:
        eval_pairs = None

    in_channels = len(resolve_band_indices(cfg["band_mode"]))
    eval_ds = Landslide4SenseDataset(
        args.img_dir,
        args.mask_dir,
        band_mode=cfg["band_mode"],
        stats_path=args.stats_path or cfg.get("stats_path"),
        augment=False,
        file_pairs=eval_pairs,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    backbone_name = cfg.get("effective_backbone", cfg["backbone"])
    model_kwargs = {
        "backbone_name": backbone_name,
        "in_channels": in_channels,
        "num_classes": 2,
        "pretrained": False,
    }
    if cfg["model_type"] == "dinov3":
        model_kwargs.update(
            {
                "img_size": cfg.get("effective_img_size", cfg.get("img_size", 256)),
                "freeze_backbone": cfg.get("freeze_backbone", True),
                "unfreeze_last_k": cfg.get("unfreeze_last_k", 0),
                "fusion_type": cfg.get("fusion_type", "cross_attn"),
                "attn_radius": cfg.get("attn_radius", None),
                "allow_dinov2_fallback": False,
            }
        )
    elif cfg["model_type"] == "ms_only":
        model_kwargs = {
            "in_channels": in_channels,
            "num_classes": 2,
            "embed_dim": 384,
            "decoder_dim": 256,
            "grid_size": 16,
        }

    model = build_model(cfg["model_type"], **model_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    meter = BinarySegmentationMeter(threshold=args.threshold)
    use_amp = device.type == "cuda"
    for batch in tqdm(eval_loader, desc=f"Eval ({args.split})"):
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
        meter.update(logits, masks)

    m = meter.compute()
    result = {
        "run": cfg["exp_name"],
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "num_samples": len(eval_ds),
        "threshold": args.threshold,
        "effective_backbone": backbone_name,
        "f1": round(m["f1"], 5),
        "iou": round(m["iou_landslide"], 5),
        "miou": round(m["miou"], 5),
        "precision": round(m["precision"], 5),
        "recall": round(m["recall"], 5),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
