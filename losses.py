"""
losses.py (CE/Dice/Focal + optional Tversky/Focal-Tversky) + Auto Class Weights
==============================================================================

本文件做了两类关键兼容：
1) 你 train_full.py 里传入 ComboLossConfig(use_tversky=..., use_focal_tversky=...) 不再报错
2) build_class_weights_from_counts 支持 bg_w_min/bg_w_max/normalize 这些别名参数，避免接口不匹配

并修复 Effective Number 在像素级 n(1e6~1e8) 下的数值/饱和问题：
- 提供数值稳定版 effective-num：使用 log1p / expm1 计算 (1 - beta^n)
- 提供 suggest_beta_from_max_count：beta≈1-1/max_count（可配 scale）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Beta suggestion (for pixel-level counts)
# =============================================================================
def suggest_beta_from_max_count(max_count: int, scale: float = 1.0) -> float:
    """
    经验法：beta ≈ 1 - 1/(scale * max_count)，max_count 使用最大类别像素数。
    scale>1 会使 beta 更接近 1（权重差异更敏感）。

    例：max_count≈5.85e7 => beta≈0.9999999829
    """
    max_count = int(max(1, max_count))
    scale = float(max(1e-12, scale))
    beta = 1.0 - 1.0 / (scale * float(max_count))
    beta = float(np.clip(beta, 0.0, 1.0 - 1e-12))
    return beta


# =============================================================================
# Class weights
# =============================================================================
def compute_class_weights_effective_num(
    class_counts: np.ndarray,
    beta: float = 0.9999,
    normalize_mean1: bool = True
) -> np.ndarray:
    """
    Class-Balanced Loss (Effective Number of Samples), Cui et al. CVPR 2019
    weight = (1 - beta) / (1 - beta^n)

    数值稳定：
    1 - beta^n = 1 - exp(n*log(beta)) = -expm1(n*log(beta))
    """
    counts = class_counts.astype(np.float64, copy=False)
    beta = float(beta)
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0,1), got {beta}")

    w = np.zeros_like(counts, dtype=np.float64)

    # log(beta) 稳定写法：log(beta)=log1p(-(1-beta))
    log_beta = np.log1p(-(1.0 - beta))

    for i, n in enumerate(counts):
        if n <= 0:
            w[i] = 0.0
            continue
        x = n * log_beta  # negative
        den = -np.expm1(x)  # 1 - exp(x)
        if den <= 0:
            den = 1e-12
        w[i] = (1.0 - beta) / den

    if normalize_mean1:
        valid = w > 0
        if np.any(valid):
            m = float(np.mean(w[valid]))
            if m <= 0:
                m = 1.0
            w = w / m

    return w.astype(np.float32)


def compute_class_weights_median_freq(
    class_counts: np.ndarray,
    eps: float = 1.0,
    normalize_mean1: bool = True
) -> np.ndarray:
    """
    Median Frequency Balancing（像素频率近似）
    w_c = median(freq) / (freq_c + eps)
    """
    counts = class_counts.astype(np.float64, copy=False)
    total = float(np.sum(counts))
    if total <= 0:
        return np.ones_like(counts, dtype=np.float32)

    freq = counts / total
    valid = freq > 0
    med = float(np.median(freq[valid])) if np.any(valid) else 1.0

    w = np.zeros_like(freq, dtype=np.float64)
    w[valid] = med / (freq[valid] + float(eps))

    if normalize_mean1 and np.any(valid):
        m = float(np.mean(w[valid]))
        if m <= 0:
            m = 1.0
        w = w / m

    return w.astype(np.float32)


def clamp_bg_weight(weights: np.ndarray, bg_index: int, bg_min: float, bg_max: float) -> np.ndarray:
    w = weights.astype(np.float32, copy=True)
    if 0 <= bg_index < w.shape[0]:
        w[bg_index] = float(np.clip(w[bg_index], bg_min, bg_max))
    return w


def apply_sleep_classes(weights: np.ndarray, sleep_classes: Optional[Sequence[int]] = None) -> np.ndarray:
    w = weights.astype(np.float32, copy=True)
    if sleep_classes:
        for c in sleep_classes:
            c = int(c)
            if 0 <= c < w.shape[0]:
                w[c] = 0.0
    return w


def renorm_mean1(weights: np.ndarray) -> np.ndarray:
    w = weights.astype(np.float32, copy=True)
    valid = w > 0
    if np.any(valid):
        m = float(np.mean(w[valid]))
        if m <= 0:
            m = 1.0
        w = w / m
    return w


def build_class_weights_from_counts(
    class_counts: np.ndarray,
    mode: str = "effective_num",
    beta: float = 0.9999,
    num_classes: Optional[int] = None,
    bg_index: int = 0,
    bg_min: float = 0.2,
    bg_max: float = 1.0,
    sleep_classes: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
    normalize_mean1: bool = True,
    # ---- 兼容别名参数：你 train_full.py 可能传这些 ----
    bg_w_min: Optional[float] = None,
    bg_w_max: Optional[float] = None,
    normalize: Optional[bool] = None,
) -> torch.Tensor:
    """
    兼容两种调用方式：
      build_class_weights_from_counts(..., bg_w_min=..., bg_w_max=..., normalize=True)
    或：
      build_class_weights_from_counts(..., bg_min=..., bg_max=..., normalize_mean1=True)

    返回 torch.Tensor(C,)
    """
    if num_classes is None:
        num_classes = int(len(class_counts))

    # alias mapping
    if bg_w_min is not None:
        bg_min = float(bg_w_min)
    if bg_w_max is not None:
        bg_max = float(bg_w_max)
    if normalize is not None:
        normalize_mean1 = bool(normalize)

    if mode == "effective_num":
        w = compute_class_weights_effective_num(class_counts, beta=beta, normalize_mean1=normalize_mean1)
    elif mode == "median_freq":
        w = compute_class_weights_median_freq(class_counts, eps=1.0, normalize_mean1=normalize_mean1)
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")

    # 先 clamp bg，避免背景代价太低导致 FP 泛滥；再整体 renorm
    w = clamp_bg_weight(w, bg_index=bg_index, bg_min=bg_min, bg_max=bg_max)
    w = apply_sleep_classes(w, sleep_classes=sleep_classes)
    w = renorm_mean1(w)

    if len(w) != num_classes:
        raise ValueError(f"class_counts length {len(w)} != num_classes {num_classes}")

    return torch.tensor(w, dtype=torch.float32, device=device)


# =============================================================================
# Loss implementations
# =============================================================================
class SoftDiceLoss(nn.Module):
    def __init__(self, num_classes: int, smooth: float = 1.0, ignore_classes: Optional[Sequence[int]] = None):
        super().__init__()
        self.num_classes = int(num_classes)
        self.smooth = float(smooth)
        self.ignore_classes = set(int(x) for x in (ignore_classes or []))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C = self.num_classes
        probs = torch.softmax(logits, dim=1)
        target_1h = F.one_hot(target.long(), num_classes=C).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        inter = torch.sum(probs * target_1h, dims)
        denom = torch.sum(probs + target_1h, dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)

        keep = [i for i in range(C) if i not in self.ignore_classes]
        if len(keep) == 0:
            return logits.new_tensor(0.0)
        return 1.0 - dice[keep].mean()


class TverskyLoss(nn.Module):
    """
    Tversky Loss（可控 FP/FN 权衡）
    alpha ↑ -> 更惩罚 FP（误报）
    beta  ↑ -> 更惩罚 FN（漏报）
    """
    def __init__(self, num_classes: int, alpha: float = 0.3, beta: float = 0.7,
                 smooth: float = 1.0, ignore_classes: Optional[Sequence[int]] = None):
        super().__init__()
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)
        self.ignore_classes = set(int(x) for x in (ignore_classes or []))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C = self.num_classes
        probs = torch.softmax(logits, dim=1)
        target_1h = F.one_hot(target.long(), num_classes=C).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        tp = torch.sum(probs * target_1h, dims)
        fp = torch.sum(probs * (1.0 - target_1h), dims)
        fn = torch.sum((1.0 - probs) * target_1h, dims)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        keep = [i for i in range(C) if i not in self.ignore_classes]
        if len(keep) == 0:
            return logits.new_tensor(0.0)
        return 1.0 - tversky[keep].mean()


class FocalTverskyLoss(nn.Module):
    """Focal-Tversky: (1 - Tversky)^gamma"""
    def __init__(self, num_classes: int, alpha: float = 0.3, beta: float = 0.7, gamma: float = 1.33,
                 smooth: float = 1.0, ignore_classes: Optional[Sequence[int]] = None):
        super().__init__()
        self.base = TverskyLoss(
            num_classes=num_classes, alpha=alpha, beta=beta, smooth=smooth, ignore_classes=ignore_classes
        )
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base_loss = self.base(logits, target)  # = 1 - tversky
        return torch.pow(base_loss, self.gamma)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = alpha  # (C,)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        p = torch.exp(logp)

        target = target.long()
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, target.unsqueeze(1)).squeeze(1)

        loss = -((1.0 - p_t) ** self.gamma) * logp_t

        if self.alpha is not None:
            # alpha: (C,) -> gather by target (N,H,W)
            at = self.alpha.gather(0, target.view(-1)).view_as(target)
            loss = loss * at

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# =============================================================================
# ComboLoss (config + wrapper)
# =============================================================================
@dataclass
class ComboLossConfig:
    # baseline
    use_ce: bool = True
    use_dice: bool = True
    use_focal: bool = False

    # optional (default OFF, keep baseline unchanged)
    use_tversky: bool = False
    use_focal_tversky: bool = False

    # weights
    ce_weight: float = 1.0
    dice_weight: float = 0.5

    focal_weight: float = 0.5
    focal_gamma: float = 2.0

    tversky_weight: float = 0.5
    tv_alpha: float = 0.3
    tv_beta: float = 0.7

    focal_tversky_weight: float = 0.5
    ft_gamma: float = 1.33


class ComboLoss(nn.Module):
    """
    返回：(loss_tensor, logs_dict)
    logs 包含：
      loss_ce, loss_dice, loss_focal, loss_tversky, loss_focal_tversky, loss_total（未启用则不存在）
    """
    def __init__(self,
                 num_classes: int,
                 class_weights: Optional[torch.Tensor] = None,
                 cfg: ComboLossConfig = ComboLossConfig(),
                 dice_ignore_classes: Optional[Sequence[int]] = None):
        super().__init__()
        self.cfg = cfg

        self.ce = nn.CrossEntropyLoss(weight=class_weights) if cfg.use_ce else None
        self.dice = SoftDiceLoss(num_classes=num_classes, ignore_classes=dice_ignore_classes) if cfg.use_dice else None
        self.focal = FocalLoss(gamma=cfg.focal_gamma, alpha=class_weights) if cfg.use_focal else None

        self.tversky = TverskyLoss(
            num_classes=num_classes, alpha=cfg.tv_alpha, beta=cfg.tv_beta,
            ignore_classes=dice_ignore_classes
        ) if cfg.use_tversky else None

        self.focal_tversky = FocalTverskyLoss(
            num_classes=num_classes, alpha=cfg.tv_alpha, beta=cfg.tv_beta, gamma=cfg.ft_gamma,
            ignore_classes=dice_ignore_classes
        ) if cfg.use_focal_tversky else None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = logits.new_tensor(0.0)
        logs: Dict[str, float] = {}

        if self.ce is not None:
            ce = self.ce(logits, target)
            total = total + self.cfg.ce_weight * ce
            logs["loss_ce"] = float(ce.detach().cpu().item())

        if self.dice is not None:
            dl = self.dice(logits, target)
            total = total + self.cfg.dice_weight * dl
            logs["loss_dice"] = float(dl.detach().cpu().item())

        if self.focal is not None:
            fl = self.focal(logits, target)
            total = total + self.cfg.focal_weight * fl
            logs["loss_focal"] = float(fl.detach().cpu().item())

        if self.tversky is not None:
            tl = self.tversky(logits, target)
            total = total + self.cfg.tversky_weight * tl
            logs["loss_tversky"] = float(tl.detach().cpu().item())

        if self.focal_tversky is not None:
            ftl = self.focal_tversky(logits, target)
            total = total + self.cfg.focal_tversky_weight * ftl
            logs["loss_focal_tversky"] = float(ftl.detach().cpu().item())

        logs["loss_total"] = float(total.detach().cpu().item())
        return total, logs
