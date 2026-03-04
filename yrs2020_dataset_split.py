"""
GWL / YRS Dataset Loader (PyTorch) - Flat Structure + On-the-fly Split + Cache
============================================================================

你的要求（必须遵守）：
- 当前任务：四分类（0..3）
- 标签重映射规则：(raw 3,4)->0, raw 5->3
- 物理结构：扁平化存储（磁盘上不区分 train/val/test 文件夹）
- split：on-the-fly random split（默认 0.8/0.1/0.1），固定 seed
- 为保证论文/消融可复现：支持 split_cache（json）落盘 & 读取

影像：
- 6通道 GeoTIFF (float32)
标签：
- 单通道 GeoTIFF (uint8), raw 类别ID 0..5
- 读取时 remap 为 0..3（见 _remap_mask_to_4class）

Ignore Index：
- None（不需要 ignore_index），mask 范围必须在 0..3

预处理：
1) NaN -> 0.0
2) clip 到 [0,1]
3) image -> torch.float32, mask -> torch.long(int64)
"""

from __future__ import annotations

import os
import glob
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import rasterio
except Exception as e:
    raise ImportError("需要 rasterio 读取 GeoTIFF：pip install rasterio") from e


def _list_tifs(folder: str) -> List[str]:
    exts = ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
    files: List[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def _read_image(path: str) -> np.ndarray:
    with rasterio.open(path) as ds:
        img = ds.read()  # (C,H,W)
    return img.astype(np.float32, copy=False)


def _read_mask(path: str) -> np.ndarray:
    with rasterio.open(path) as ds:
        m = ds.read(1)  # (H,W)
    return m.astype(np.int64, copy=False)


def _remap_mask_to_4class(mask: np.ndarray) -> np.ndarray:
    """
    raw -> train 0..3
    0 -> 0
    1 -> 1
    2 -> 2
    3,4 -> 0
    5 -> 3
    other -> 0
    """
    m = mask.astype(np.int64, copy=False)
    out = np.zeros_like(m, dtype=np.int64)
    out[m == 1] = 1
    out[m == 2] = 2
    out[m == 5] = 3
    return out


def _preprocess_image(img: np.ndarray, nan_value: float = 0.0, clip_min: float = 0.0, clip_max: float = 1.0) -> np.ndarray:
    img = np.nan_to_num(img, nan=nan_value, posinf=clip_max, neginf=clip_min)
    img = np.clip(img, clip_min, clip_max)
    return img


@dataclass
class YRSDatasetConfig:
    base_dir: str = r"/root/autodl-tmp/project"
    mode: str = "data_final"
    images_subdir: str = "images"
    labels_subdir: str = "labels"

    in_channels: int = 6
    num_classes: int = 4
    remap_4class_from_6: bool = True
    ignore_index: Optional[int] = None

    nan_value: float = 0.0
    clip_min: float = 0.0
    clip_max: float = 1.0

    augment: bool = False
    seed: int = 42
    strict_pairing: bool = True


@dataclass
class SplitConfig:
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42
    split_cache_path: Optional[str] = None


def build_pairs(base_dir: str, mode: str = "data_final",
                images_subdir: str = "images", labels_subdir: str = "labels",
                strict_pairing: bool = True) -> List[Tuple[str, str]]:
    root = os.path.join(base_dir, mode)
    img_dir = os.path.join(root, images_subdir)
    lab_dir = os.path.join(root, labels_subdir)

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"images_dir not found: {img_dir}")
    if not os.path.isdir(lab_dir):
        raise FileNotFoundError(f"labels_dir not found: {lab_dir}")

    img_files = _list_tifs(img_dir)
    if len(img_files) == 0:
        raise FileNotFoundError(f"No tif found under: {img_dir}")

    pairs: List[Tuple[str, str]] = []
    for img_path in img_files:
        name = os.path.basename(img_path)
        lab_path = os.path.join(lab_dir, name)
        if os.path.exists(lab_path):
            pairs.append((img_path, lab_path))
        else:
            if strict_pairing:
                raise FileNotFoundError(f"Label missing for image: {img_path} -> {lab_path}")
    if len(pairs) == 0:
        raise RuntimeError("No paired samples found.")
    return pairs


def split_pairs(pairs: List[Tuple[str, str]],
                ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
                seed: int = 42,
                split_cache_path: Optional[str] = None) -> Dict[str, List[Tuple[str, str]]]:
    """
    split_cache_path:
    - 若存在 -> 直接读取，保证完全可复现
    - 不存在 -> 生成并落盘（json），同时返回 split
    """
    if split_cache_path and os.path.exists(split_cache_path):
        with open(split_cache_path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        def _load(lst):
            return [(x["image"], x["label"]) for x in lst]

        return {"train": _load(obj["train"]), "val": _load(obj["val"]), "test": _load(obj["test"])}

    r_train, r_val, r_test = ratios
    if abs((r_train + r_val + r_test) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    # 确保顺序稳定，再 shuffle（避免文件系统遍历顺序差异）
    pairs_sorted = sorted(pairs, key=lambda x: (os.path.basename(x[0]).lower(), x[0]))

    idx = np.arange(len(pairs_sorted))
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)

    n = len(idx)
    n_train = int(n * r_train)
    n_val = int(n * r_val)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    split = {
        "train": [pairs_sorted[i] for i in train_idx],
        "val": [pairs_sorted[i] for i in val_idx],
        "test": [pairs_sorted[i] for i in test_idx],
    }

    if split_cache_path:
        os.makedirs(os.path.dirname(split_cache_path), exist_ok=True)

        def _dump(lst):
            return [{"image": a, "label": b} for (a, b) in lst]

        with open(split_cache_path, "w", encoding="utf-8") as f:
            json.dump({"train": _dump(split["train"]), "val": _dump(split["val"]), "test": _dump(split["test"])},
                      f, ensure_ascii=False, indent=2)

    return split


class YRS2020Dataset(Dataset):
    def __init__(self, cfg: YRSDatasetConfig, pairs: List[Tuple[str, str]]):
        self.cfg = cfg
        self.pairs = pairs

        if cfg.augment:
            np.random.seed(cfg.seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < 0.5:
            img = img[:, :, ::-1].copy()
            mask = mask[:, ::-1].copy()
        if np.random.rand() < 0.5:
            img = img[:, ::-1, :].copy()
            mask = mask[::-1, :].copy()
        k = np.random.randint(0, 4)
        if k > 0:
            img = np.rot90(img, k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
        return img, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, lab_path = self.pairs[idx]

        img = _read_image(img_path)
        if img.shape[0] != self.cfg.in_channels:
            raise ValueError(f"in_channels mismatch: got={img.shape[0]} expected={self.cfg.in_channels} file={img_path}")

        img = _preprocess_image(img, nan_value=self.cfg.nan_value, clip_min=self.cfg.clip_min, clip_max=self.cfg.clip_max)

        mask = _read_mask(lab_path)
        if self.cfg.num_classes == 4 and self.cfg.remap_4class_from_6:
            mask = _remap_mask_to_4class(mask)

        if self.cfg.ignore_index is None:
            mn, mx = int(mask.min()), int(mask.max())
            if mn < 0 or mx >= self.cfg.num_classes:
                raise ValueError(f"mask out of range: min={mn} max={mx} num_classes={self.cfg.num_classes} file={lab_path}")

        if self.cfg.augment:
            img, mask = self._augment(img, mask)

        return {
            "image": torch.from_numpy(img).float(),
            "mask": torch.from_numpy(mask).long(),
            "image_path": img_path,
            "mask_path": lab_path,
        }
