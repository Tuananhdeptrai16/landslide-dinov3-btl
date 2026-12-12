#!/usr/bin/env python3
"""
Step 1 Diagnostic: Verify whether a dual-branch model actually uses the MS branch
by rolling MS features across samples in each batch during validation:
    orig = model.ms_branch.forward
    model.ms_branch.forward = lambda x, target_hw: orig(x, target_hw).roll(1, dims=0)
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
def _eval_once(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    meter = BinarySegmentationMeter(threshold=0.5)
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
        meter.update(logits, masks)
    return meter.compute()


def main() -> None:
    p = argparse.ArgumentParser(description="Check MS branch usage via batch-roll permutation test")
    p.add_argument("--checkpoints", nargs="+", required=True, help="Paths to best.pth checkpoints (e.g., R3 and R4)")
    p.add_argument("--img_dir", type=str, required=True)
    p.add_argument("--mask_dir", type=str, required=True)
    p.add_argument("--stats_path", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--output", type=str, default="outputs/ms_usage_roll_check.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]

        _, val_pairs = create_train_val_split(
            args.img_dir, args.mask_dir, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
        )
        in_channels = len(resolve_band_indices(cfg["band_mode"]))
        val_ds = Landslide4SenseDataset(
            args.img_dir,
            args.mask_dir,
            band_mode=cfg["band_mode"],
            stats_path=args.stats_path or cfg.get("stats_path"),
            augment=False,
            file_pairs=val_pairs,
        )
        # drop_last=False; batch_size >= 2 ensures roll(1, dims=0) permutes every sample
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

        backbone_name = cfg.get("effective_backbone", cfg["backbone"])
        model = build_model(
            cfg["model_type"],
            backbone_name=backbone_name,
            in_channels=in_channels,
            num_classes=2,
            pretrained=False,
            img_size=cfg.get("effective_img_size", cfg.get("img_size", 256)),
            freeze_backbone=cfg.get("freeze_backbone", True),
            unfreeze_last_k=cfg.get("unfreeze_last_k", 0),
            fusion_type=cfg.get("fusion_type", "cross_attn"),
            attn_radius=cfg.get("attn_radius", None),
            allow_dinov2_fallback=False,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        normal = _eval_once(model, val_loader, device)

        orig = model.ms_branch.forward
        model.ms_branch.forward = lambda x, target_hw: orig(x, target_hw).roll(1, dims=0)
        rolled = _eval_once(model, val_loader, device)
        model.ms_branch.forward = orig

        entry = {
            "run": cfg["exp_name"],
            "normal_f1_pct": round(normal["f1"] * 100.0, 2),
            "rolled_f1_pct": round(rolled["f1"] * 100.0, 2),
            "delta_f1_pct": round((rolled["f1"] - normal["f1"]) * 100.0, 2),
            "normal_iou_pct": round(normal["iou_landslide"] * 100.0, 2),
            "rolled_iou_pct": round(rolled["iou_landslide"] * 100.0, 2),
        }
        results.append(entry)
        print(
            f"[{entry['run']}] Normal F1 = {entry['normal_f1_pct']:.2f}% | "
            f"Rolled MS F1 = {entry['rolled_f1_pct']:.2f}% | Delta = {entry['delta_f1_pct']:+.2f}%"
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved roll diagnostic to {args.output}")


if __name__ == "__main__":
    main()
