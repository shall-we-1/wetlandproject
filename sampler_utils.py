"""
sampler_utils.py - Rare-class sampling for patch datasets
=========================================================

目的：
- 解决 C1/C2 极稀有导致 batch 经常看不到有效像素，梯度噪声大、mIoU 抖动大
- 提供 WeightedRandomSampler（按稀有类像素数加权）用于稳定训练

本项目标签说明（raw 0..5 -> train 0..3 四分类）：
- raw 0 -> 0
- raw 1 -> 1
- raw 2 -> 2
- raw 3,4 -> 0  (草地/裸地并入背景/其他)
- raw 5 -> 3

样本权重（与你的要求一致）：
w_i = (count(rare_classes)+eps)^alpha
- rare_classes 默认 [1,2]（C1/C2）
- eps 防止 0
- alpha 控制重采样强度（0.5~1.0 常用）
"""

from __future__ import annotations

import os
from typing import List, Tuple, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

import rasterio


def _remap_mask_to_4class(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.int64, copy=False)
    out = np.zeros_like(m, dtype=np.int64)
    out[m == 1] = 1
    out[m == 2] = 2
    out[m == 5] = 3
    return out


def compute_rare_count(mask_path: str,
                       rare_classes: Sequence[int] = (1, 2),
                       remap_4class_from_6: bool = True) -> int:
    """返回该样本中稀有类像素总数（默认 C1+C2）"""
    with rasterio.open(mask_path) as ds:
        m = ds.read(1)

    if remap_4class_from_6:
        m = _remap_mask_to_4class(m)
    else:
        m = m.astype(np.int64, copy=False)

    cnt = 0
    for c in rare_classes:
        cnt += int(np.count_nonzero(m == int(c)))
    return cnt


def build_sample_weights(pairs: List[Tuple[str, str]],
                         rare_classes: Sequence[int] = (1, 2),
                         alpha: float = 0.8,
                         eps: float = 1.0,
                         remap_4class_from_6: bool = True,
                         cache_path: Optional[str] = None) -> np.ndarray:
    """
    扫描每个 mask 计算样本权重（用于 WeightedRandomSampler）。

    返回 weights: shape (N,)
    并可缓存到 npy（避免重复扫描）
    """
    if cache_path and os.path.exists(cache_path):
        obj = np.load(cache_path, allow_pickle=True).item()
        return obj["weights"].astype(np.float32)

    rare_cnts = np.zeros((len(pairs),), dtype=np.float64)
    for i, (_, mpath) in enumerate(pairs):
        rare_cnts[i] = compute_rare_count(mpath, rare_classes=rare_classes, remap_4class_from_6=remap_4class_from_6)

    # w_i = (rare + eps)^alpha
    weights = np.power(rare_cnts + float(eps), float(alpha))

    # 归一化到均值=1（便于解释与日志）
    mean = float(np.mean(weights)) if weights.size > 0 else 1.0
    if mean <= 0:
        mean = 1.0
    weights = weights / mean

    weights = weights.astype(np.float32)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, {"weights": weights, "rare_counts": rare_cnts})

    return weights


def make_weighted_sampler(weights: np.ndarray,
                          num_samples: Optional[int] = None,
                          replacement: bool = True) -> WeightedRandomSampler:
    w = torch.from_numpy(weights.astype(np.float64))
    if num_samples is None:
        num_samples = len(weights)
    return WeightedRandomSampler(weights=w, num_samples=num_samples, replacement=replacement)
