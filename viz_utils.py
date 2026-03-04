"""
Visualization utilities (save predictions as PNG)
=================================================
- 保存 (GT, Pred) 并排图，方便你写论文/汇报
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image


def _default_palette(num_classes: int):
    # 简单可区分调色板（不追求审美，够用）
    # 返回 (num_classes, 3)
    rng = np.random.RandomState(42)
    pal = rng.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    pal[0] = np.array([0, 0, 0], dtype=np.uint8)  # background black
    return pal


def colorize_mask(mask: np.ndarray, num_classes: int, palette: Optional[np.ndarray] = None) -> np.ndarray:
    if palette is None:
        palette = _default_palette(num_classes)
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(num_classes):
        out[mask == c] = palette[c]
    return out


def save_pred_grid(save_dir: str,
                   step_tag: str,
                   images: torch.Tensor,
                   gt: torch.Tensor,
                   pred: torch.Tensor,
                   num_classes: int,
                   max_items: int = 4):
    """
    images: (N,C,H,W) 仅用于命名，不做可视化（多通道不好直接显示）
    gt/pred: (N,H,W)
    """
    os.makedirs(save_dir, exist_ok=True)
    n = min(images.shape[0], max_items)
    palette = _default_palette(num_classes)

    for i in range(n):
        g = gt[i].detach().cpu().numpy().astype(np.int64)
        p = pred[i].detach().cpu().numpy().astype(np.int64)
        g_rgb = colorize_mask(g, num_classes, palette)
        p_rgb = colorize_mask(p, num_classes, palette)

        grid = np.concatenate([g_rgb, p_rgb], axis=1)  # side-by-side
        Image.fromarray(grid).save(os.path.join(save_dir, f"{step_tag}_idx{i}_GT_PRED.png"))
