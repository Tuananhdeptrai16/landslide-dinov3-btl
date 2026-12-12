#!/usr/bin/env python3
"""
Compute per-channel mean/std and class-imbalance EDA statistics
on the Landslide4Sense-2022 Training split (zero data leakage).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.landslide4sense import create_train_val_split

BAND_NAMES = [
    "B1_Coastal", "B2_Blue", "B3_Green", "B4_Red",
    "B5_RedEdge1", "B6_RedEdge2", "B7_RedEdge3", "B8_NIR",
    "B8A_NarrowNIR", "B9_WaterVapor", "B11_SWIR1", "B12_SWIR2",
    "B13_Slope", "B14_DEM",
]


def read_h5(path: str, preferred_key: str) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        key = preferred_key if preferred_key in hf else list(hf.keys())[0]
        return hf[key][:]


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA & channel stats for Landslide4Sense")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to TrainData/img")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to TrainData/mask")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="outputs/train_stats.json")
    args = parser.parse_args()

    train_pairs, val_pairs = create_train_val_split(
        args.img_dir, args.mask_dir, val_ratio=args.val_ratio, seed=args.seed
    )

    channel_sum = np.zeros(14, dtype=np.float64)
    channel_sq_sum = np.zeros(14, dtype=np.float64)
    total_pixels = 0
    pos_pixels = 0
    pos_images = 0
    nan_count = 0

    for img_path, mask_path in tqdm(train_pairs, desc="Scanning Train Split"):
        img = read_h5(img_path, "img").astype(np.float64)
        if img.shape[0] == 14 and img.shape[-1] != 14:
            img = np.transpose(img, (1, 2, 0))
        nan_count += int(np.isnan(img).sum())
        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

        flat = img.reshape(-1, 14)
        channel_sum += flat.sum(axis=0)
        channel_sq_sum += (flat ** 2).sum(axis=0)
        total_pixels += flat.shape[0]

        if mask_path is not None:
            mask = (read_h5(mask_path, "mask") > 0).astype(np.int64)
            n_pos = int(mask.sum())
            pos_pixels += n_pos
            if n_pos > 0:
                pos_images += 1

    mean = channel_sum / total_pixels
    var = np.maximum(channel_sq_sum / total_pixels - mean ** 2, 1e-8)
    std = np.sqrt(var)

    stats = {
        "num_train_images": len(train_pairs),
        "num_val_images": len(val_pairs),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "total_train_pixels": int(total_pixels),
        "landslide_pixels": int(pos_pixels),
        "landslide_pixel_ratio_pct": round(100.0 * pos_pixels / max(total_pixels, 1), 4),
        "images_with_landslide": int(pos_images),
        "images_with_landslide_pct": round(100.0 * pos_images / max(len(train_pairs), 1), 2),
        "nan_values_replaced": int(nan_count),
        "band_names": BAND_NAMES,
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\nSaved EDA & normalization stats to {args.output}")
    print(f"Train samples: {len(train_pairs)} | Val samples: {len(val_pairs)}")
    print(
        f"Landslide pixels: {stats['landslide_pixel_ratio_pct']:.4f}% "
        f"| Images containing landslide: {stats['images_with_landslide_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
