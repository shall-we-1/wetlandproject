"""
metrics.py (safe + multiple mean protocols + sleep classes)
===========================================================

核心改动：
A) 彻底修复 divide warning：统一使用 np.divide(out=..., where=...)
B) 同时输出 4 套 macro 口径（mIoU/mF1）：
   - macro_all
   - macro_present_gt
   - macro_exclude_bg
   - macro_present_gt_exclude_bg  (推荐主指标)
C) 兼容 sleep_classes：可在均值计算时忽略某些类别（不改 head，不重映射 mask）
D) 输出 per-class: IoU/F1/Precision/Recall/Support(GT像素数)
E) 日志可打印“参与均值计算的类别列表”

依赖：numpy, torch
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """
    num/den 的安全写法：分母为0 -> 输出0，且不触发 runtime warning。
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=(den != 0))
    return out


@dataclass
class MacroAverages:
    miou_macro_all: float
    miou_macro_present_gt: float
    miou_macro_exclude_bg: float
    miou_macro_present_gt_exclude_bg: float

    mf1_macro_all: float
    mf1_macro_present_gt: float
    mf1_macro_exclude_bg: float
    mf1_macro_present_gt_exclude_bg: float

    present_gt_classes: List[int]
    present_gt_exclude_bg_classes: List[int]
    ignored_sleep_classes: List[int]
    bg_index: int


@dataclass
class PerClassMetrics:
    iou: np.ndarray
    f1: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    support: np.ndarray  # GT pixels per class


@dataclass
class MetricsResult:
    pixel_acc: float
    macro: MacroAverages
    per_class: PerClassMetrics
    conf_mat: np.ndarray


class ConfusionMatrixMeter:
    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.conf = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds, targets: (N,H,W) int64
        p = preds.detach().cpu().numpy().astype(np.int64).reshape(-1)
        t = targets.detach().cpu().numpy().astype(np.int64).reshape(-1)

        # only keep valid targets within [0, C-1]
        k = (t >= 0) & (t < self.num_classes)
        t = t[k]
        p = p[k]
        cm = np.bincount(self.num_classes * t + p, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
        self.conf += cm

    def reset(self):
        self.conf[:] = 0

    def compute(self,
                bg_index: int = 0,
                sleep_classes: Optional[Sequence[int]] = None,
                ignore_sleep_in_macro: bool = True) -> MetricsResult:
        """
        计算：
        - pixel_acc
        - per-class: iou/f1/precision/recall/support
        - macro 4套口径（可选择在宏均值中忽略 sleep_classes）
        """
        cm = self.conf
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0).astype(np.float64) - tp
        fn = cm.sum(axis=1).astype(np.float64) - tp

        support = cm.sum(axis=1).astype(np.int64)

        iou = safe_divide(tp, tp + fp + fn)
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2.0 * precision * recall, precision + recall)

        pixel_acc = float(tp.sum() / (cm.sum() + 1e-12))

        per_class = PerClassMetrics(
            iou=iou,
            f1=f1,
            precision=precision,
            recall=recall,
            support=support
        )

        C = cm.shape[0]
        bg_index = int(bg_index)
        sleep = sorted(set(int(x) for x in (sleep_classes or [])))
        sleep_set = set(sleep)

        idx_all = list(range(C))

        present_gt = [i for i in range(C) if support[i] > 0]
        ex_bg = [i for i in range(C) if i != bg_index]
        present_gt_ex_bg = [i for i in present_gt if i != bg_index]

        def _filter_sleep(idxs: List[int]) -> List[int]:
            if not ignore_sleep_in_macro:
                return idxs
            return [i for i in idxs if i not in sleep_set]

        idx_present_f = _filter_sleep(present_gt)
        idx_ex_bg_f = _filter_sleep(ex_bg)
        idx_present_ex_bg_f = _filter_sleep(present_gt_ex_bg)

        def _mean(arr: np.ndarray, idxs: List[int]) -> float:
            if len(idxs) == 0:
                return 0.0
            return float(np.mean(arr[idxs]))

        macro = MacroAverages(
            miou_macro_all=_mean(iou, idx_all),
            miou_macro_present_gt=_mean(iou, idx_present_f),
            miou_macro_exclude_bg=_mean(iou, idx_ex_bg_f),
            miou_macro_present_gt_exclude_bg=_mean(iou, idx_present_ex_bg_f),

            mf1_macro_all=_mean(f1, idx_all),
            mf1_macro_present_gt=_mean(f1, idx_present_f),
            mf1_macro_exclude_bg=_mean(f1, idx_ex_bg_f),
            mf1_macro_present_gt_exclude_bg=_mean(f1, idx_present_ex_bg_f),

            present_gt_classes=present_gt,
            present_gt_exclude_bg_classes=present_gt_ex_bg,
            ignored_sleep_classes=sleep,
            bg_index=bg_index
        )

        return MetricsResult(
            pixel_acc=pixel_acc,
            macro=macro,
            per_class=per_class,
            conf_mat=cm.copy()
        )


def format_perclass_table(result: MetricsResult, num_classes: int, class_names: Optional[List[str]] = None) -> str:
    """
    返回可直接打印到日志的 per-class 表格（ASCII）。
    """
    pc = result.per_class
    C = int(num_classes)
    names = class_names if (class_names is not None and len(class_names) == C) else [f"C{i}" for i in range(C)]

    header = f"{'cls':>3} {'name':>8} {'support':>10} {'IoU':>8} {'F1':>8} {'Prec':>8} {'Rec':>8}"
    lines = [header, "-" * len(header)]
    for i in range(C):
        lines.append(
            f"{i:>3d} {names[i]:>8} {int(pc.support[i]):>10d} "
            f"{pc.iou[i]:>8.4f} {pc.f1[i]:>8.4f} {pc.precision[i]:>8.4f} {pc.recall[i]:>8.4f}"
        )
    return "\n".join(lines)


def format_macro_summary(result: MetricsResult, ignore_sleep_in_macro: bool) -> str:
    m = result.macro
    present = m.present_gt_classes
    present_ex_bg = m.present_gt_exclude_bg_classes
    sleep = m.ignored_sleep_classes
    bg = m.bg_index

    lines = []
    lines.append(f"参与均值计算 / Classes for macro (present_gt): {present}")
    lines.append(f"参与均值计算 / Classes for macro (present_gt_exclude_bg, bg={bg}): {present_ex_bg}")
    lines.append(f"sleep/ignored classes: {sleep} (ignore_sleep_in_macro={ignore_sleep_in_macro})")
    lines.append(
        "mIoU: "
        f"macro_all={m.miou_macro_all:.6f} | "
        f"macro_present_gt={m.miou_macro_present_gt:.6f} | "
        f"macro_exclude_bg={m.miou_macro_exclude_bg:.6f} | "
        f"macro_present_gt_exclude_bg={m.miou_macro_present_gt_exclude_bg:.6f}"
    )
    lines.append(
        "mF1 : "
        f"macro_all={m.mf1_macro_all:.6f} | "
        f"macro_present_gt={m.mf1_macro_present_gt:.6f} | "
        f"macro_exclude_bg={m.mf1_macro_exclude_bg:.6f} | "
        f"macro_present_gt_exclude_bg={m.mf1_macro_present_gt_exclude_bg:.6f}"
    )
    return "\n".join(lines)
