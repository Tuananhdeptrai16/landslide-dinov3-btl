#!/usr/bin/env python3
"""
Reproducible Training & Evaluation Pipeline for Landslide4Sense-2022 (Runs R1–R7).

Outputs saved inside `outputs/<exp_name>/`:
- config.yaml         : Full hyperparameters, seed, CLI command, effective backbone
- train_log.csv       : Per-epoch train/val loss, F1, IoU, Precision, Recall
- training_curves.png : Loss & Val F1/IoU curves
- metrics.json        : Best Val metrics, params (trainable/total), train time, GPU name
- best.pth            : Best checkpoint selected by Val F1 (Landslide class)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import Landslide4SenseDataset, create_train_val_split, resolve_band_indices
from src.losses import build_loss
from src.metrics import BinarySegmentationMeter
from src.models import build_model

INPUT_DESC_MAP = {
    "rgb": "RGB (3ch: B4,B3,B2)",
    "s2_12": "Sentinel-2 (12ch: B1..B12)",
    "all_14": "14ch (B1..B12 + Slope + DEM)",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_training_curves(history: List[Dict[str, float]], out_path: str) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_f1"] for h in history]
    val_iou = [h["val_iou"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    axes[0].plot(epochs, train_loss, label="Train Loss", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_f1, label="Val F1 (Landslide)", linewidth=2, color="tab:green")
    axes[1].plot(epochs, val_iou, label="Val IoU (Landslide)", linewidth=2, color="tab:orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_optimizer(model: nn.Module, lr: float, backbone_lr_mult: float, weight_decay: float):
    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone.") or name.startswith("encoder."):
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if other_params:
        param_groups.append({"params": other_params, "lr": lr})

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    running_loss = 0.0
    n_samples = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

    return running_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    meter = BinarySegmentationMeter(threshold=0.5)
    running_loss = 0.0
    n_samples = 0

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        meter.update(logits, masks)
        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

    metrics = meter.compute()
    metrics["loss"] = running_loss / max(n_samples, 1)
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Landslide4Sense-2022 models (R1-R7)")
    # Data
    p.add_argument("--img_dir", type=str, required=True)
    p.add_argument("--mask_dir", type=str, required=True)
    p.add_argument("--stats_path", type=str, default=None)
    p.add_argument("--band_mode", type=str, default="all_14", choices=["rgb", "s2_12", "all_14"])
    p.add_argument("--val_ratio", type=float, default=0.15)
    # Model
    p.add_argument("--model_type", type=str, required=True, choices=["unet_resnet", "dinov3", "ms_only"])
    p.add_argument("--backbone", type=str, default="vit_small_patch16_dinov3.lvd1689m")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--fusion_type", type=str, default="cross_attn", choices=["none", "cross_attn", "concat"])
    p.add_argument("--attn_radius", type=int, default=None, help="Chebyshev radius for local cross-attn (R3': 1)")
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--unfreeze_last_k", type=int, default=0, help="Unfreeze last K ViT blocks (R7)")
    p.add_argument("--no_dinov2_fallback", action="store_true")
    p.add_argument("--no_pretrained", action="store_true")
    # Training
    p.add_argument("--loss", type=str, default="dice_bce", choices=["dice_bce", "ce", "dice_focal", "dice", "bce", "focal"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone_lr_mult", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    # Metadata & Output
    p.add_argument("--exp_name", type=str, required=True, help="e.g., R1_unet_14ch, R3_dinov3_cross_attn")
    p.add_argument("--run_desc", type=str, default="")
    p.add_argument("--output_dir", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"

    train_pairs, val_pairs = create_train_val_split(
        args.img_dir, args.mask_dir, val_ratio=args.val_ratio, seed=args.seed
    )
    in_channels = len(resolve_band_indices(args.band_mode))

    train_ds = Landslide4SenseDataset(
        args.img_dir, args.mask_dir, band_mode=args.band_mode,
        stats_path=args.stats_path, augment=True, file_pairs=train_pairs,
    )
    val_ds = Landslide4SenseDataset(
        args.img_dir, args.mask_dir, band_mode=args.band_mode,
        stats_path=args.stats_path, augment=False, file_pairs=val_pairs,
    )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=use_amp, drop_last=True,
        worker_init_fn=seed_worker, generator=dl_generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=use_amp,
        worker_init_fn=seed_worker,
    )

    model_kwargs = {
        "backbone_name": args.backbone,
        "in_channels": in_channels,
        "num_classes": 2,
        "pretrained": not args.no_pretrained,
    }
    if args.model_type == "dinov3":
        model_kwargs.update(
            {
                "img_size": args.img_size,
                "freeze_backbone": args.freeze_backbone,
                "unfreeze_last_k": args.unfreeze_last_k,
                "fusion_type": args.fusion_type,
                "attn_radius": args.attn_radius,
                "allow_dinov2_fallback": not args.no_dinov2_fallback,
            }
        )
    elif args.model_type == "ms_only":
        model_kwargs = {
            "in_channels": in_channels,
            "num_classes": 2,
            "embed_dim": 384,
            "decoder_dim": 256,
            "grid_size": 16,
        }

    model = build_model(args.model_type, **model_kwargs).to(device)
    effective_backbone = getattr(model, "effective_backbone", args.backbone)
    effective_img_size = getattr(model, "img_size", 128)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cfg_dict = dict(vars(args))
    cfg_dict.update(
        {
            "effective_backbone": effective_backbone,
            "effective_img_size": effective_img_size,
            "optimizer": "AdamW",
            "scheduler": "WarmupCosine",
            "threshold": 0.5,
            "gpu_name": gpu_name,
            "command": "python " + " ".join(shlex.quote(a) for a in sys.argv),
        }
    )
    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_dict, f, sort_keys=False, allow_unicode=True)

    print(
        f"[{args.exp_name}] GPU: {gpu_name} | Backbone: {effective_backbone} | "
        f"Params: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M"
    )

    criterion = build_loss(args.loss)
    optimizer = build_optimizer(model, args.lr, args.backbone_lr_mult, args.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(1, args.warmup_epochs))
        progress = (epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_f1 = -1.0
    best_row: Dict[str, float] = {}
    history: List[Dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp)
        val_m = evaluate(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_m["loss"], 5),
            "val_f1": round(val_m["f1"], 5),
            "val_iou": round(val_m["iou_landslide"], 5),
            "val_miou": round(val_m["miou"], 5),
            "val_precision": round(val_m["precision"], 5),
            "val_recall": round(val_m["recall"], 5),
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"tr_loss={tr_loss:.4f} val_loss={val_m['loss']:.4f} | "
            f"F1={val_m['f1']:.4f} IoU={val_m['iou_landslide']:.4f} "
            f"P={val_m['precision']:.4f} R={val_m['recall']:.4f}"
        )

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            best_row = dict(row)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg_dict,
                    "metrics": best_row,
                },
                exp_dir / "best.pth",
            )

    elapsed_min = (time.time() - start_time) / 60.0

    # Save train_log.csv
    csv_fields = [
        "epoch", "train_loss", "val_loss", "val_f1", "val_iou",
        "val_miou", "val_precision", "val_recall",
    ]
    with open(exp_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(history)

    save_training_curves(history, str(exp_dir / "training_curves.png"))

    metrics_out = {
        "run": args.exp_name,
        "run_desc": args.run_desc or f"{args.model_type} ({effective_backbone}, fusion={args.fusion_type})",
        "input_desc": INPUT_DESC_MAP.get(args.band_mode, args.band_mode),
        "effective_backbone": effective_backbone,
        "loss": args.loss,
        "seed": args.seed,
        "best_epoch": int(best_row.get("epoch", 0)),
        "val_f1": best_row.get("val_f1", 0.0),
        "val_iou": best_row.get("val_iou", 0.0),
        "val_miou": best_row.get("val_miou", 0.0),
        "val_precision": best_row.get("val_precision", 0.0),
        "val_recall": best_row.get("val_recall", 0.0),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_params_m": round(trainable_params / 1e6, 3),
        "total_params_m": round(total_params / 1e6, 3),
        "train_time_min": round(elapsed_min, 2),
        "gpu_name": gpu_name,
    }
    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    print(
        f"\nDone [{args.exp_name}]! Best Val F1 = {best_f1:.4f} | "
        f"Saved config.yaml, train_log.csv, metrics.json, best.pth -> {exp_dir}"
    )


if __name__ == "__main__":
    main()
