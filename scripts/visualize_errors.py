#!/usr/bin/env python3
"""
Qualitative & Failure Case Visualizer for each run (`outputs/<run>/predictions/`).

Exports:
- 4 best/correct prediction images: `correct_1.png` .. `correct_4.png`
- 4 failure case images (FP/FN):    `failure_1.png` .. `failure_4.png`
- Combined summary grid:            `predictions_grid.png`
Format per image: 3 panels [RGB | Mask thật (Ground Truth) | Dự đoán (Prediction)].
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import Landslide4SenseDataset, create_train_val_split, resolve_band_indices
from src.models import build_model


def _percentile_stretch(img: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    lo = np.percentile(img, low)
    hi = np.percentile(img, high)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _read_raw_rgb(img_path: str) -> np.ndarray:
    with h5py.File(img_path, "r") as hf:
        key = "img" if "img" in hf else list(hf.keys())[0]
        arr = hf[key][:].astype(np.float32)
    if arr.shape[0] == 14 and arr.shape[-1] != 14:
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.nan_to_num(arr, nan=0.0)
    # Sentinel-2 RGB = B4 (3), B3 (2), B2 (1)
    return np.stack([_percentile_stretch(arr[:, :, c]) for c in (3, 2, 1)], axis=-1)


def _save_single_triplet(item: dict, out_path: Path, tag: str) -> None:
    rgb = _read_raw_rgb(item["img_path"])
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3), dpi=150)
    titles = ["Sentinel-2 RGB", "Mask thật (GT)", f"Dự đoán (F1={item['f1']:.2f})"]

    axes[0].imshow(rgb)
    axes[1].imshow(item["gt"], cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(item["pred"], cmap="gray", vmin=0, vmax=1)

    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{tag} — {item['id']} (TP={item['tp']}, FP={item['fp']}, FN={item['fn']})", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_grid(samples: List[dict], title: str, out_path: Path) -> None:
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(9.5, 2.9 * n), dpi=150)
    if n == 1:
        axes = axes[None, :]

    col_titles = ["Sentinel-2 RGB", "Mask thật (GT)", "Dự đoán (Pred)"]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=11, fontweight="bold")

    for r, item in enumerate(samples):
        rgb = _read_raw_rgb(item["img_path"])
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{item['tag']}\n{item['id']}\nF1={item['f1']:.2f}", fontsize=9)
        axes[r, 1].imshow(item["gt"], cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(item["pred"], cmap="gray", vmin=0, vmax=1)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Export 4 correct + 4 failure prediction images per run")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to outputs/<run>/best.pth")
    p.add_argument("--img_dir", type=str, required=True)
    p.add_argument("--mask_dir", type=str, required=True)
    p.add_argument("--stats_path", type=str, default=None)
    p.add_argument("--num_each", type=int, default=4, help="Number of correct and failure images each")
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    out_dir = ckpt_path.parent / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    _, val_pairs = create_train_val_split(
        args.img_dir, args.mask_dir, val_ratio=cfg["val_ratio"], seed=cfg["seed"]
    )
    in_channels = len(resolve_band_indices(cfg["band_mode"]))
    val_ds = Landslide4SenseDataset(
        args.img_dir, args.mask_dir, band_mode=cfg["band_mode"],
        stats_path=args.stats_path or cfg.get("stats_path"),
        augment=False, file_pairs=val_pairs,
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2)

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

    records = []
    for batch in val_loader:
        imgs = batch["image"].to(device)
        masks = batch["mask"].numpy()
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(np.int64)

        for i in range(len(masks)):
            gt = masks[i]
            pr = preds[i]
            tp = int(((gt == 1) & (pr == 1)).sum())
            fp = int(((gt == 0) & (pr == 1)).sum())
            fn = int(((gt == 1) & (pr == 0)).sum())
            if (tp + fn) == 0 and fp == 0:
                continue
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            records.append(
                {
                    "id": batch["id"][i],
                    "img_path": batch["img_path"][i],
                    "gt": gt,
                    "pred": pr,
                    "f1": f1,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "errors": fp + fn,
                }
            )

    # 4 correct cases (highest F1 on patches that actually contain landslide)
    pos_records = [r for r in records if (r["tp"] + r["fn"]) > 0]
    best_cases = sorted(pos_records, key=lambda x: (-x["f1"], x["errors"]))[: args.num_each]
    best_ids = {x["id"] for x in best_cases}

    # 4 failure cases (lowest F1 with largest FP/FN errors, disjoint from best_cases)
    rem_records = [r for r in records if r["id"] not in best_ids]
    failure_cases = sorted(rem_records, key=lambda x: (x["f1"], -x["errors"]))[: args.num_each]

    combined = []
    for idx, item in enumerate(best_cases, start=1):
        item["tag"] = f"Đúng #{idx}"
        _save_single_triplet(item, out_dir / f"correct_{idx}.png", item["tag"])
        combined.append(item)

    for idx, item in enumerate(failure_cases, start=1):
        item["tag"] = f"Sai #{idx}"
        _save_single_triplet(item, out_dir / f"failure_{idx}.png", item["tag"])
        combined.append(item)

    _save_grid(combined, f"{cfg['exp_name']} — 4 Ảnh Đúng & 4 Ảnh Sai", out_dir / "predictions_grid.png")
    print(f"Exported {len(best_cases)} correct + {len(failure_cases)} failure images to {out_dir}")


if __name__ == "__main__":
    main()
