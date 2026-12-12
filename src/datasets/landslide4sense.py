"""
Landslide4Sense-2022 PyTorch Dataset & Preprocessing Pipeline.

Dataset structure (HDF5):
- Images: img/image_X.h5 -> key 'img', shape (128, 128, 14), float32
    Bands 0..11 (1-12): Sentinel-2 multispectral (B1..B12)
        Note: RGB in Sentinel-2 = B4 (idx 3), B3 (idx 2), B2 (idx 1)
    Band 12 (13): ALOS PALSAR Slope
    Band 13 (14): ALOS PALSAR DEM (Elevation)
- Masks: mask/mask_X.h5 -> key 'mask', shape (128, 128), int/uint8 {0, 1}
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

# Sentinel-2 RGB band indices (0-based): B4 (Red)=3, B3 (Green)=2, B2 (Blue)=1
RGB_BAND_INDICES = [3, 2, 1]
SENTINEL2_BAND_INDICES = list(range(12))
ALL_14_BAND_INDICES = list(range(14))

BAND_PRESETS: Dict[str, List[int]] = {
    "rgb": RGB_BAND_INDICES,
    "s2_12": SENTINEL2_BAND_INDICES,
    "all_14": ALL_14_BAND_INDICES,
}

# Fallback global statistics (computed on Landslide4Sense TrainData)
# Users should still run scripts/compute_stats.py on their exact train split
# to guarantee zero data leakage.
DEFAULT_MEAN_14 = np.array(
    [
        -0.4914, -0.3074, -0.1277, -0.0625, 0.0439, 0.0803, 0.0644,
        0.0802, 0.3000, 0.4082, 0.0823, 0.0516, 0.3338, 0.7819,
    ],
    dtype=np.float32,
)
DEFAULT_STD_14 = np.array(
    [
        0.9325, 0.8775, 0.8860, 0.8869, 0.8857, 0.8418, 0.8354,
        0.8491, 0.9061, 1.6072, 0.8848, 0.9232, 0.9018, 1.2913,
    ],
    dtype=np.float32,
)


def resolve_band_indices(band_mode: str | Sequence[int]) -> List[int]:
    if isinstance(band_mode, str):
        if band_mode not in BAND_PRESETS:
            raise ValueError(
                f"Unknown band_mode '{band_mode}'. Choose from {list(BAND_PRESETS.keys())}."
            )
        return list(BAND_PRESETS[band_mode])
    return [int(i) for i in band_mode]


def load_channel_stats(stats_path: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    if stats_path:
        if os.path.isfile(stats_path):
            with open(stats_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            mean = np.array(data["mean"], dtype=np.float32)
            std = np.array(data["std"], dtype=np.float32)
            std = np.where(std < 1e-6, 1.0, std)
            return mean, std
        print(
            f"[WARNING] stats_path '{stats_path}' not found; falling back to DEFAULT_MEAN_14/STD_14."
        )
    return DEFAULT_MEAN_14.copy(), DEFAULT_STD_14.copy()


def _find_h5_pairs(img_dir: str, mask_dir: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.h5")))
    if not img_files:
        raise FileNotFoundError(f"No .h5 image files found in: {img_dir}")

    pairs: List[Tuple[str, Optional[str]]] = []
    for img_path in img_files:
        if mask_dir is None:
            pairs.append((img_path, None))
            continue

        fname = os.path.basename(img_path)
        # Landslide4Sense convention: image_1.h5 <-> mask_1.h5
        mask_name = fname.replace("image_", "mask_")
        mask_path = os.path.join(mask_dir, mask_name)
        if not os.path.isfile(mask_path):
            # Fallback: identical filename
            alt_mask_path = os.path.join(mask_dir, fname)
            if os.path.isfile(alt_mask_path):
                mask_path = alt_mask_path
            else:
                raise FileNotFoundError(
                    f"Mask not found for {img_path} (checked {mask_path} and {alt_mask_path})"
                )
        pairs.append((img_path, mask_path))
    return pairs


def _read_h5_array(path: str, preferred_key: str) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        if preferred_key in hf:
            arr = hf[preferred_key][:]
        else:
            first_key = list(hf.keys())[0]
            arr = hf[first_key][:]
    return arr


class Landslide4SenseDataset(Dataset):
    """
    PyTorch Dataset for Landslide4Sense-2022 multi-band HDF5 patches.

    Applies physically-valid geometric augmentations (random flips and 90-deg rotations)
    to avoid distorting physical meaning of Sentinel-2 spectra, Slope, and DEM.
    """

    def __init__(
        self,
        img_dir: str,
        mask_dir: Optional[str] = None,
        band_mode: str | Sequence[int] = "all_14",
        stats_path: Optional[str] = None,
        augment: bool = False,
        file_pairs: Optional[List[Tuple[str, Optional[str]]]] = None,
    ) -> None:
        self.band_indices = resolve_band_indices(band_mode)
        self.augment = augment
        self.mean_14, self.std_14 = load_channel_stats(stats_path)
        self.mean = self.mean_14[self.band_indices][:, None, None]
        self.std = self.std_14[self.band_indices][:, None, None]

        if file_pairs is not None:
            self.pairs = file_pairs
        else:
            self.pairs = _find_h5_pairs(img_dir, mask_dir)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        img_path, mask_path = self.pairs[idx]

        # Read image: expected (H, W, 14) -> transpose to (C, H, W)
        img = _read_h5_array(img_path, "img").astype(np.float32)
        if img.ndim == 3 and img.shape[-1] == 14:
            img = np.transpose(img, (2, 0, 1))
        elif img.ndim != 3 or img.shape[0] != 14:
            raise ValueError(f"Unexpected image shape {img.shape} in {img_path}")

        # Replace NaN/Inf safely before normalization
        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
        img = img[self.band_indices]
        img = (img - self.mean) / self.std

        mask: Optional[np.ndarray] = None
        if mask_path is not None:
            mask = _read_h5_array(mask_path, "mask").astype(np.int64)
            mask = (mask > 0).astype(np.int64)

        if self.augment:
            # Horizontal flip
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=2).copy()
                if mask is not None:
                    mask = np.flip(mask, axis=1).copy()
            # Vertical flip
            if np.random.rand() < 0.5:
                img = np.flip(img, axis=1).copy()
                if mask is not None:
                    mask = np.flip(mask, axis=0).copy()
            # Random 90-degree rotation
            k = np.random.randint(0, 4)
            if k > 0:
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
                if mask is not None:
                    mask = np.rot90(mask, k=k, axes=(0, 1)).copy()

        sample: Dict[str, torch.Tensor | str] = {
            "image": torch.from_numpy(img).float(),
            "id": Path(img_path).stem,
            "img_path": img_path,
        }
        if mask is not None:
            sample["mask"] = torch.from_numpy(mask).long()
        return sample


def create_train_val_split(
    img_dir: str,
    mask_dir: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[str, Optional[str]]], List[Tuple[str, Optional[str]]]]:
    """Deterministic train/val split when ValidationData masks are hidden."""
    pairs = _find_h5_pairs(img_dir, mask_dir)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(pairs))
    n_val = max(1, int(len(pairs) * val_ratio))
    val_idx = set(indices[:n_val].tolist())
    train_pairs = [p for i, p in enumerate(pairs) if i not in val_idx]
    val_pairs = [p for i, p in enumerate(pairs) if i in val_idx]
    return train_pairs, val_pairs
