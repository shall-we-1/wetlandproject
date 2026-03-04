"""
train_full.py (4-class + Plateau Scheduler + EarlyStopping + Auto Weights + Rare Sampling)
========================================================================================

背景信息（必须遵守）
- 当前任务：四分类（0..3），标签重映射：(raw 3,4)->0, raw 5->3
- 模型：ResNet50 backbone + UNet++ decoder，Deep Supervision=False，Transformer=OFF（默认）
- Loss：ComboLoss（默认 CE=True + Dice=True，Focal=False）
- best.pth 监控指标：mIoU macro_present_gt_exclude_bg（present_exbg）

这轮必须落地的改动：
1) ReduceLROnPlateau（监控 val mIoU(present_exbg)）
   - 平台期不降 LR => 只是在“抖动碰运气”；降 LR 才能把波动转为细爬升
2) EarlyStopping（监控 val mIoU(present_exbg)）
   - 指标进入平台且波动大，不早停会浪费大量算力
3) 类别权重策略：从训练集统计自动计算（Effective Number / Median Frequency）
   - bg=0.1 会让预测背景代价太低 -> 不确定区域更容易误判为前景，导致 C1 精度差、IoU 上限低
   - C1/C2 稀有：权重必须显著大于 C3（否则梯度被大类主导，学习不稳）
4) 稀有类采样（WeightedRandomSampler）
   - batch 经常看不到 C1/C2，梯度更新噪声大 -> 指标抖动
5) 固化 split（可复现）
   - 默认在 run_dir 下生成 split_seedXX.json，并在后续读取
6) Loss 组合可扩展（默认行为不变）
   - 可选启用 Focal / Tversky / Focal-Tversky（默认 OFF）

AMP 兼容：
- 你云端 PyTorch 版本较旧：使用 torch.cuda.amp.autocast / torch.cuda.amp.GradScaler（PyTorch 1.x 兼容）
"""

from __future__ import annotations

import os
import csv
import json
import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional
from contextlib import nullcontext

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from yrs2020_dataset_split import YRSDatasetConfig, build_pairs, split_pairs, YRS2020Dataset
from losses import (
    build_class_weights_from_counts,
    ComboLoss, ComboLossConfig,
)
from metrics import ConfusionMatrixMeter, format_perclass_table, format_macro_summary
from checkpointing import save_checkpoint, try_resume, torch_load
from viz_utils import save_pred_grid
from sampler_utils import build_sample_weights, make_weighted_sampler

from seg_unetpp_r50 import ResNet50UNetPP
from seg_unetpp_r50_trans import ResNet50UNetPP_Trans, TransformerConfig


# -------------------------
# Utils
# -------------------------
def _now():
    return time.strftime("%Y%m%d_%H%M%S")


def parse_int_list(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out = []
    for p in parts:
        out.append(int(p))
    out = sorted(list(dict.fromkeys(out)))
    return out


def compute_train_class_stats(pairs_train: List[tuple],
                              num_classes: int,
                              remap_4class_from_6: bool = True,
                              cache_path: Optional[str] = None) -> np.ndarray:
    """
    扫描 train split 的 mask，统计每类像素数（remap 后 0..3）。
    - 第一次会扫描全部 mask（可能耗时），建议缓存到 json
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return np.array(obj["class_counts"], dtype=np.int64)

    import rasterio

    def _remap(m: np.ndarray) -> np.ndarray:
        if not remap_4class_from_6:
            return m.astype(np.int64, copy=False)
        out = np.zeros_like(m, dtype=np.int64)
        out[m == 1] = 1
        out[m == 2] = 2
        out[m == 5] = 3
        return out

    counts = np.zeros((num_classes,), dtype=np.int64)
    for _, mpath in pairs_train:
        with rasterio.open(mpath) as ds:
            m = ds.read(1)
        m = _remap(m)
        bc = np.bincount(m.reshape(-1), minlength=num_classes)
        counts += bc.astype(np.int64)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"class_counts": counts.tolist()}, f, ensure_ascii=False, indent=2)

    return counts


class EarlyStopping:
    """
    EarlyStopping（监控 present_exbg）
    - start_epoch：避免前期误停
    - min_delta：最小提升阈值（等价于 threshold）
    - patience：允许无提升的连续 epoch 数
    """
    def __init__(self, patience: int = 10, min_delta: float = 0.002, start_epoch: int = 10):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.start_epoch = int(start_epoch)
        self.best = -1e9
        self.bad_epochs = 0

    def step(self, epoch: int, metric: float) -> (bool, str):
        if epoch < self.start_epoch:
            if metric > self.best:
                self.best = metric
            return False, f"warmup(start_epoch={self.start_epoch})"

        if metric > self.best + self.min_delta:
            self.best = metric
            self.bad_epochs = 0
            return False, "improved"
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                return True, f"no_improve {self.bad_epochs} epochs (patience={self.patience}, min_delta={self.min_delta})"
            return False, f"no_improve {self.bad_epochs}/{self.patience}"


def write_innovations(run_dir: str, cfg: Dict[str, Any]):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "INNOVATIONS.md")
    lines = []
    lines.append("# Innovations used in this run\n\n")
    lines.append("> 自动生成：记录本次实验启用的模块/策略（用于论文创新点与消融实验说明）\n\n")

    lines.append("## Data / Label\n")
    lines.append("- Four-class training (0..3) by remapping raw labels: (3,4)->0, 5->3\n")
    lines.append(f"- Split cache: {cfg['data']['split_cache']} (first run generates, later runs load)\n\n")

    lines.append("## Model\n")
    lines.append(f"- Num classes: {cfg['model']['num_classes']}\n")
    lines.append("- Backbone: ResNet50 (multi-channel conv1 adapted)\n")
    lines.append("- Decoder: UNet++ (nested skip)\n")
    lines.append(f"- Transformer: {cfg['model']['use_transformer']}\n")
    lines.append(f"- Deep Supervision: {cfg['model']['deep_supervision']}\n\n")

    lines.append("## Loss / Imbalance\n")
    lines.append(f"- Loss: CE={cfg['loss']['use_ce']} Dice={cfg['loss']['use_dice']} Focal={cfg['loss']['use_focal']} "
                 f"Tversky={cfg['loss']['use_tversky']} FocalTversky={cfg['loss']['use_focal_tversky']}\n")
    lines.append(f"- Auto class weights: mode={cfg['loss']['cw_mode']} beta={cfg['loss']['cw_beta']} bg_clamp=[{cfg['loss']['bg_w_min']},{cfg['loss']['bg_w_max']}]\n")
    lines.append(f"- Computed class weights: {cfg['loss']['class_weights']}\n")
    lines.append(f"- WeightedRandomSampler: {cfg['sampler']['enabled']} rare_classes={cfg['sampler']['rare_classes']} "
                 f"alpha={cfg['sampler']['alpha']} eps={cfg['sampler']['eps']}\n\n")

    lines.append("## Scheduler / EarlyStopping\n")
    lines.append("- ReduceLROnPlateau monitors val mIoU(present_exbg) to turn plateau 'luck' into stable fine climbing.\n")
    lines.append(f"- Plateau: enabled={cfg['sched']['enabled']} factor={cfg['sched']['factor']} patience={cfg['sched']['patience']} threshold={cfg['sched']['threshold']} min_lr={cfg['sched']['min_lr']}\n")
    lines.append(f"- EarlyStopping: enabled={cfg['early_stop']['enabled']} patience={cfg['early_stop']['patience']} min_delta={cfg['early_stop']['min_delta']} start_epoch={cfg['early_stop']['start_epoch']}\n\n")

    lines.append("## Engineering\n")
    lines.append(f"- AMP (torch.cuda.amp): {cfg['train']['amp']}\n")
    lines.append("- Checkpoint: last.pth + best.pth (best by mIoU macro_present_gt_exclude_bg)\n")
    lines.append("- Resume restores: model/optimizer/scaler/scheduler\n")
    lines.append("- Logs: console + csv + tensorboard + json + per-class csv\n")
    lines.append("- Visualization: save GT/PRED png each epoch\n")

    # Paper-level exports (post TEST)
    if "paper_outputs" in cfg:
        po = cfg["paper_outputs"]
        lines.append("\n## Paper Outputs\n")
        lines.append(f"- Enabled: {po.get('enabled', True)} (set --no_paper_outputs to disable)\n")
        lines.append("- Export after TEST(best): confusion raw/norm(csv) + heatmap(png) + perclass(csv) + error_breakdown(json)\n")
        hc = po.get("hard_cases", {})
        lines.append(
            f"- Hard cases: enabled={hc.get('enabled', False)} top_k={hc.get('k', 20)} "
            f"target_class={hc.get('target_class', 1)} include_no_gt={hc.get('include_no_gt', False)} "
            f"save_image={hc.get('save_image', False)}\n"
        )

    # ✅ 一定要在 if 外面写文件（否则没 paper_outputs 时不会写 INNOVATIONS）
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


# -------------------------
# Train / Eval
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool, deep_supervision: bool):
    model.train()
    total = 0.0
    n = 0
    log_accum = {}

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else nullcontext

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx(enabled=(amp and device.type == "cuda")):
            out = model(img)

            # Deep supervision 可扩展（当前默认 False）
            if deep_supervision and isinstance(out, list):
                weights = [0.1, 0.2, 0.3, 0.4]
                loss_sum = img.new_tensor(0.0)
                logs_sum = {}
                for o, w in zip(out, weights):
                    loss_i, logs_i = criterion(o, msk)
                    loss_sum = loss_sum + float(w) * loss_i
                    for k, v in logs_i.items():
                        logs_sum[k] = logs_sum.get(k, 0.0) + float(w) * float(v)
                loss = loss_sum
                logs = logs_sum
            else:
                if isinstance(out, list):
                    out = out[-1]
                loss, logs = criterion(out, msk)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total += float(loss.detach().cpu().item())
        n += 1
        for k, v in logs.items():
            log_accum[k] = log_accum.get(k, 0.0) + float(v)

    avg = total / max(n, 1)
    for k in list(log_accum.keys()):
        log_accum[k] = log_accum[k] / max(n, 1)
    log_accum["loss_total"] = avg
    return avg, log_accum


@torch.no_grad()
def eval_one_epoch(model, loader, device, num_classes: int,
                   bg_index: int,
                   sleep_classes: List[int],
                   ignore_sleep_in_macro: bool,
                   save_vis_dir: Optional[str] = None, vis_max_items: int = 4, epoch: int = 0,
                   deep_supervision: bool = False):
    model.eval()
    meter = ConfusionMatrixMeter(num_classes=num_classes)

    saved = False
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)

        out = model(img)
        if deep_supervision and isinstance(out, list):
            out = out[-1]
        elif isinstance(out, list):
            out = out[-1]

        pred = torch.argmax(out, dim=1)
        meter.update(pred, msk)

        if save_vis_dir and (not saved):
            save_pred_grid(save_vis_dir, step_tag=f"ep{epoch:03d}", images=img, gt=msk, pred=pred,
                           num_classes=num_classes, max_items=vis_max_items)
            saved = True

    result = meter.compute(bg_index=bg_index, sleep_classes=sleep_classes, ignore_sleep_in_macro=ignore_sleep_in_macro)
    return result


def save_perclass_csv(path: str, result, num_classes: int):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc = result.per_class
    import csv as _csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["class", "support", "iou", "f1", "precision", "recall"])
        for c in range(num_classes):
            w.writerow([c, int(pc.support[c]), float(pc.iou[c]), float(pc.f1[c]), float(pc.precision[c]), float(pc.recall[c])])


def load_model_weights_best(best_path: str, model, device):
    """
    优先 weights_only=True（新版本避免 FutureWarning）
    旧版本不支持则自动忽略（checkpointing.torch_load）
    """
    if not os.path.exists(best_path):
        raise FileNotFoundError(best_path)

    try:
        obj = torch_load(best_path, map_location=device, weights_only=True)
        if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            model.load_state_dict(obj["model"])
            return "load best: weights_only=True, key=model"
        if isinstance(obj, dict) and all(hasattr(v, "shape") for v in obj.values()):
            model.load_state_dict(obj)
            return "load best: weights_only=True, state_dict"
        raise RuntimeError("weights_only=True loaded object not recognized")
    except Exception as e1:
        obj = torch_load(best_path, map_location=device, weights_only=False)
        if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            model.load_state_dict(obj["model"])
            return f"load best: fallback full (reason: {type(e1).__name__})"
        if isinstance(obj, dict) and all(hasattr(v, "shape") for v in obj.values()):
            model.load_state_dict(obj)
            return f"load best: fallback state_dict (reason: {type(e1).__name__})"
        raise



# -------------------------
# Paper-level exports (post TEST)
# -------------------------
def _parse_class_names(num_classes: int, names_str: str) -> List[str]:
    s = (names_str or "").strip()
    if not s:
        return [f"class{i}" for i in range(num_classes)]
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) != num_classes:
        # 向后兼容：长度不匹配时回退默认
        return [f"class{i}" for i in range(num_classes)]
    return parts


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=(den != 0))
    return out


def export_confusion_matrices(run_dir: str, conf_mat: np.ndarray, class_names: List[str]) -> Dict[str, str]:
    """
    导出三份 confusion matrix CSV + 一张热力图 PNG（matplotlib，无 seaborn）
    - raw: 原始像素计数
    - norm_gt: 行归一化（每行除以该 GT 类总像素） -> 观察 FN 去向
    - norm_pred: 列归一化（每列除以该 Pred 类总像素） -> 观察 FP 来源
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(conf_mat, dtype=np.int64)
    C = cm.shape[0]
    assert cm.shape == (C, C)

    # raw csv
    raw_path = os.path.join(run_dir, "test_confusion_raw.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + class_names)
        for i in range(C):
            w.writerow([class_names[i]] + [int(x) for x in cm[i].tolist()])

    # norm by GT (row)
    row_sum = cm.sum(axis=1, keepdims=True).astype(np.float64)
    cm_norm_gt = _safe_divide(cm.astype(np.float64), row_sum)
    norm_gt_path = os.path.join(run_dir, "test_confusion_norm_gt.csv")
    with open(norm_gt_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + class_names)
        for i in range(C):
            w.writerow([class_names[i]] + [f"{cm_norm_gt[i, j]:.6f}" for j in range(C)])

    # norm by Pred (col)
    col_sum = cm.sum(axis=0, keepdims=True).astype(np.float64)
    cm_norm_pred = _safe_divide(cm.astype(np.float64), col_sum)
    norm_pred_path = os.path.join(run_dir, "test_confusion_norm_pred.csv")
    with open(norm_pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + class_names)
        for i in range(C):
            w.writerow([class_names[i]] + [f"{cm_norm_pred[i, j]:.6f}" for j in range(C)])

    # heatmap (use norm_gt for paper readability, with raw counts as annotation)
    fig_path = os.path.join(run_dir, "test_confusion.png")
    fig = plt.figure(figsize=(7.2, 6.0), dpi=200)
    ax = fig.add_subplot(111)
    im = ax.imshow(cm_norm_gt, interpolation="nearest")
    ax.set_title("Confusion Matrix (Normalized by GT)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_xticks(np.arange(C))
    ax.set_yticks(np.arange(C))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    # annotate
    for i in range(C):
        for j in range(C):
            val = cm_norm_gt[i, j]
            cnt = cm[i, j]
            txt = f"{val:.2f}\n({cnt})"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=8,
                    color=("white" if val > 0.5 else "black"))

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)

    return {
        "raw_csv": raw_path,
        "norm_gt_csv": norm_gt_path,
        "norm_pred_csv": norm_pred_path,
        "png": fig_path
    }


def export_test_perclass_csv(run_dir: str, per_class, class_names: List[str]) -> str:
    """导出稳定列名的 per-class 表（support/IoU/F1/Precision/Recall）。"""
    path = os.path.join(run_dir, "test_perclass.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "name", "support", "iou", "f1", "precision", "recall"])
        C = len(class_names)
        for c in range(C):
            w.writerow([
                c, class_names[c],
                int(per_class.support[c]),
                float(per_class.iou[c]),
                float(per_class.f1[c]),
                float(per_class.precision[c]),
                float(per_class.recall[c]),
            ])
    return path


def export_error_breakdown(run_dir: str, conf_mat: np.ndarray, class_names: List[str], focus_class: int = 1) -> str:
    """
    输出 test_error_breakdown.json：
    - per-class TP/FP/FN
    - 对 focus_class（默认 C1）额外输出 FP 来源分解（来自其它 GT 类 -> focus_pred）
    """
    cm = np.asarray(conf_mat, dtype=np.int64)
    C = cm.shape[0]

    tp = np.diag(cm).astype(np.int64)
    row_sum = cm.sum(axis=1).astype(np.int64)
    col_sum = cm.sum(axis=0).astype(np.int64)
    fn = (row_sum - tp).astype(np.int64)
    fp = (col_sum - tp).astype(np.int64)

    breakdown = {
        "class_names": class_names,
        "tp": {class_names[i]: int(tp[i]) for i in range(C)},
        "fp": {class_names[i]: int(fp[i]) for i in range(C)},
        "fn": {class_names[i]: int(fn[i]) for i in range(C)},
    }

    if 0 <= int(focus_class) < C:
        fc = int(focus_class)
        src = {}
        for gt in range(C):
            if gt == fc:
                continue
            src[class_names[gt]] = int(cm[gt, fc])
        breakdown[f"focus_class_{fc}_fp_sources"] = {
            "focus_name": class_names[fc],
            "sources_gt_to_pred_focus": src
        }

    out_path = os.path.join(run_dir, "test_error_breakdown.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(breakdown, f, ensure_ascii=False, indent=2)
    return out_path


def _save_mask_png(mask_2d: np.ndarray, path: str, num_classes: int, title: Optional[str] = None):
    """保存离散 mask 为 PNG（matplotlib，离线后端）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.asarray(mask_2d)
    fig = plt.figure(figsize=(4, 4), dpi=200)
    ax = fig.add_subplot(111)
    ax.imshow(m, vmin=0, vmax=max(0, num_classes - 1), interpolation="nearest", cmap="tab10")
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _save_quick_rgb(image_chw: torch.Tensor, path: str):
    """保存一个 quick-look RGB（取前3通道，min-max 归一化到 0-1）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = image_chw.detach().cpu().float().numpy()
    if x.shape[0] < 3:
        return
    rgb = x[:3, :, :]
    mn = float(rgb.min())
    mx = float(rgb.max())
    if mx > mn:
        rgb = (rgb - mn) / (mx - mn)
    rgb = np.transpose(rgb, (1, 2, 0))
    fig = plt.figure(figsize=(4, 4), dpi=200)
    ax = fig.add_subplot(111)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def export_hard_cases(
    model,
    loader,
    device,
    run_dir: str,
    num_classes: int,
    target_class: int = 1,
    top_k: int = 20,
    include_no_gt: bool = False,
    save_image: bool = False,
):
    """
    从 TEST 中挑选 target_class IoU 最低的 Top-K 样本，输出到 run_dir/hard_cases/：
    - *_gt.png / *_pred.png / (optional) *_img.png
    - hard_cases.csv：每张样本 per-class IoU + support

    为避免占用大量内存，采用两遍扫描：
    1) 计算每个样本的 per-class IoU（由单样本 conf_mat 推出）并选 Top-K
    2) 再跑一遍推理，仅保存被选中的样本可视化
    """
    hc_dir = os.path.join(run_dir, "hard_cases")
    os.makedirs(hc_dir, exist_ok=True)

    C = int(num_classes)
    tc = int(target_class)
    if tc < 0 or tc >= C:
        print(f"[HardCases] target_class out of range: {tc} (num_classes={C}), skip.")
        return

    def _single_conf_mat(gt: np.ndarray, pd: np.ndarray) -> np.ndarray:
        idx = (gt.astype(np.int64) * C + pd.astype(np.int64)).reshape(-1)
        bc = np.bincount(idx, minlength=C * C)
        return bc.reshape(C, C)

    def _iou_from_cm(cm: np.ndarray, c: int) -> float:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        den = tp + fp + fn
        return float(tp / den) if den > 0 else 0.0

    records = []
    model.eval()

    # pass-1: score all samples
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)

        out = model(img)
        if isinstance(out, list):
            out = out[-1]
        pred = torch.argmax(out, dim=1)

        img_paths = batch.get("image_path", None)
        if img_paths is None:
            img_paths = [f"sample_{i:06d}" for i in range(pred.shape[0])]
        if isinstance(img_paths, str):
            img_paths = [img_paths]
        elif torch.is_tensor(img_paths):
            img_paths = [str(x) for x in img_paths]

        for i in range(pred.shape[0]):
            gt_i = msk[i].detach().cpu().numpy()
            pd_i = pred[i].detach().cpu().numpy()
            cm_i = _single_conf_mat(gt_i, pd_i)

            support_tc = int(cm_i[tc, :].sum())
            if (not include_no_gt) and support_tc == 0:
                continue

            ious = [_iou_from_cm(cm_i, c) for c in range(C)]
            supports = [int(cm_i[c, :].sum()) for c in range(C)]

            base = os.path.basename(str(img_paths[i]))
            records.append({
                "image_path": str(img_paths[i]),
                "basename": base,
                "iou_target": float(ious[tc]),
                "support_target": support_tc,
                "iou_per_class": ious,
                "support_per_class": supports,
            })

    if len(records) == 0:
        print("[HardCases] No eligible samples found (maybe target class never appears).")
        return

    records.sort(key=lambda x: x["iou_target"])
    selected = records[: max(1, int(top_k))]

    # write csv
    csv_path = os.path.join(hc_dir, "hard_cases.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["rank", "basename", "image_path", f"iou_c{tc}", f"support_c{tc}"]
        header += [f"iou_c{c}" for c in range(C)] + [f"support_c{c}" for c in range(C)]
        w.writerow(header)
        for r, rec in enumerate(selected, start=1):
            row = [r, rec["basename"], rec["image_path"], rec["iou_target"], rec["support_target"]]
            row += rec["iou_per_class"] + rec["support_per_class"]
            w.writerow(row)

    # pass-2: save visualizations
    selected_set = set([rec["image_path"] for rec in selected])

    saved = 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)

        img_paths = batch.get("image_path", None)
        if img_paths is None:
            img_paths = [f"sample_{i:06d}" for i in range(img.shape[0])]
        if isinstance(img_paths, str):
            img_paths = [img_paths]
        elif torch.is_tensor(img_paths):
            img_paths = [str(x) for x in img_paths]

        if not any(str(p) in selected_set for p in img_paths):
            continue

        out = model(img)
        if isinstance(out, list):
            out = out[-1]
        pred = torch.argmax(out, dim=1)

        for i in range(img.shape[0]):
            ip = str(img_paths[i])
            if ip not in selected_set:
                continue
            base = os.path.basename(ip)
            stem = os.path.splitext(base)[0]
            tag = f"{saved+1:02d}_{stem}"

            gt_np = msk[i].detach().cpu().numpy()
            pd_np = pred[i].detach().cpu().numpy()

            _save_mask_png(gt_np, os.path.join(hc_dir, f"{tag}_gt.png"), num_classes=C, title=f"{tag} GT")
            _save_mask_png(pd_np, os.path.join(hc_dir, f"{tag}_pred.png"), num_classes=C, title=f"{tag} PRED")

            if save_image:
                _save_quick_rgb(img[i], os.path.join(hc_dir, f"{tag}_img.png"))

            saved += 1
            if saved >= len(selected):
                break
        if saved >= len(selected):
            break

    print(f"[HardCases] saved={saved}/{len(selected)} -> {hc_dir}")
    return
# -------------------------
# Main
# -------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()

    # data
    ap.add_argument("--base_dir", default=os.environ.get("YRS_BASE", r"/root/autodl-tmp/project"))
    ap.add_argument("--mode", default=os.environ.get("YRS_MODE", "data_final"))
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--split_cache", default=os.environ.get("YRS_SPLIT_CACHE", ""))  # optional; default to run_dir

    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)

    # classes
    ap.add_argument("--num_classes", type=int, default=4)
    ap.add_argument("--bg_index", type=int, default=0)
    ap.add_argument("--sleep_classes", default="")
    ap.add_argument("--ignore_sleep_in_macro", action="store_true")
    ap.set_defaults(ignore_sleep_in_macro=True)

    # model
    ap.add_argument("--in_channels", type=int, default=6)
    ap.add_argument("--base_channels", type=int, default=64)
    ap.add_argument("--deep_supervision", action="store_true")
    ap.set_defaults(deep_supervision=False)
    ap.add_argument("--use_transformer", action="store_true")  # 默认 OFF
    ap.add_argument("--t1", action="store_true")
    ap.add_argument("--t2", action="store_true")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--t1_depth", type=int, default=2)
    ap.add_argument("--t2_depth", type=int, default=1)
    ap.add_argument("--heads", type=int, default=8)

    # train
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run_dir", default=os.path.join("runs", f"exp_{_now()}"))
    # paper-level outputs (post-TEST)
    ap.add_argument("--no_paper_outputs", action="store_true",
                    help="Disable paper-level exports after TEST (confusion csv/png, perclass csv, error breakdown).")
    ap.add_argument("--paper_class_names", default="",
                    help="Comma-separated class names for tables/figures. Default: class0..class{num_classes-1}.")
    ap.add_argument("--export_hard_cases", action="store_true",
                    help="Export hard cases (top-K lowest IoU of a target class) into hard_cases/ after TEST.")
    ap.add_argument("--hard_cases_k", type=int, default=20)
    ap.add_argument("--hard_cases_class", type=int, default=1,
                    help="Target class id for hard case mining (default=1).")
    ap.add_argument("--hard_cases_include_no_gt", action="store_true",
                    help="Include samples with zero GT pixels of target class (default: only samples where target class appears in GT).")
    ap.add_argument("--hard_save_image", action="store_true",
                    help="Also save a quick-look RGB image for hard cases (first 3 channels, min-max normalized).")

    # scheduler (ReduceLROnPlateau)
    ap.add_argument("--no_plateau", action="store_true")
    ap.add_argument("--plateau_factor", type=float, default=0.5)
    ap.add_argument("--plateau_patience", type=int, default=3)
    ap.add_argument("--plateau_threshold", type=float, default=0.002)
    ap.add_argument("--plateau_min_lr", type=float, default=1e-6)

    # early stopping
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--es_patience", type=int, default=10)
    ap.add_argument("--es_min_delta", type=float, default=0.002)
    ap.add_argument("--es_start_epoch", type=int, default=10)

    # class weights (auto)
    ap.add_argument("--cw_mode", default="effective_num", choices=["effective_num", "median_freq"])

    # 关键修复：像素级 n(1e6~1e8) 下，beta 必须非常接近 1，否则 effective-num 会饱和成同权
    ap.add_argument("--cw_beta", type=float, default=0.9999999)  # 你也可以手动设 0.99999995 等
    ap.add_argument("--cw_beta_auto", action="store_true",
                    help="auto set beta = 1 - 1/(scale*max_count) based on train pixel counts")
    ap.add_argument("--cw_beta_scale", type=float, default=1.0,
                    help="beta auto scale (>1 makes beta closer to 1)")

    ap.add_argument("--bg_w_min", type=float, default=0.2)
    ap.add_argument("--bg_w_max", type=float, default=1.0)
    ap.add_argument("--class_stats_cache", default="")


    # rare sampling
    ap.add_argument("--use_weighted_sampler", action="store_true")
    ap.add_argument("--rare_classes", default="1,2")
    ap.add_argument("--sampler_alpha", type=float, default=0.8)
    ap.add_argument("--sampler_eps", type=float, default=1.0)
    ap.add_argument("--sampler_cache", default="")  # optional; default to run_dir/sampler_weights.npy

    # loss config
    ap.add_argument("--use_ce", action="store_true")
    ap.add_argument("--use_dice", action="store_true")
    ap.add_argument("--use_focal", action="store_true")
    ap.add_argument("--use_tversky", action="store_true")
    ap.add_argument("--use_focal_tversky", action="store_true")

    ap.add_argument("--ce_w", type=float, default=1.0)
    ap.add_argument("--dice_w", type=float, default=0.5)

    ap.add_argument("--focal_w", type=float, default=0.5)
    ap.add_argument("--focal_gamma", type=float, default=2.0)

    ap.add_argument("--tversky_w", type=float, default=0.5)
    ap.add_argument("--tv_alpha", type=float, default=0.3)
    ap.add_argument("--tv_beta", type=float, default=0.7)

    ap.add_argument("--focal_tversky_w", type=float, default=0.5)
    ap.add_argument("--ft_gamma", type=float, default=1.33)

    args = ap.parse_args()
    paper_outputs_enabled = (not args.no_paper_outputs)

    test_res = None        
# -------------------------
# Paper-level exports (post TEST)
# -------------------------
    # if not args.no_paper_outputs:
    #     class_names = _parse_class_names(args.num_classes, args.paper_class_names)
    #     export_confusion_matrices(args.run_dir, test_res.conf_mat, class_names=class_names)
    #     export_test_perclass_csv(args.run_dir, test_res.per_class, class_names=class_names)
    #     export_error_breakdown(args.run_dir, test_res.conf_mat, class_names=class_names, focus_class=args.hard_cases_class)

    #     if args.export_hard_cases:
    #         export_hard_cases(
    #             model=model,
    #             loader=test_loader,
    #             device=device,
    #             run_dir=args.run_dir,
    #             num_classes=args.num_classes,
    #             target_class=args.hard_cases_class,
    #             top_k=args.hard_cases_k,
    #             include_no_gt=args.hard_cases_include_no_gt,
    #             save_image=args.hard_save_image,
    #         )
    #     print("[PaperOutputs] Exported confusion/perclass/error_breakdown" + (" + hard_cases" if args.export_hard_cases else ""))
    # else:
    #     print("[PaperOutputs] Disabled by --no_paper_outputs")


    #     tm = test_res.macro
    #     print(f"TEST DONE: acc={test_res.pixel_acc:.6f} | "
    #         f"mIoU(present_exbg)={tm.miou_macro_present_gt_exclude_bg:.6f} | "
    #         f"mF1(present_exbg)={tm.mf1_macro_present_gt_exclude_bg:.6f}")
    #     print(format_macro_summary(test_res, ignore_sleep_in_macro=args.ignore_sleep_in_macro))
    #     print(format_perclass_table(test_res, num_classes=args.num_classes))

    #     tb.close()
    paper_outputs_enabled = (not args.no_paper_outputs)

    # defaults: CE+Dice baseline
    if not (args.use_ce or args.use_dice or args.use_focal or args.use_tversky or args.use_focal_tversky):
        args.use_ce = True
        args.use_dice = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "vis"), exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "tables"), exist_ok=True)

    # split cache default: run_dir/split_seedXX.json
    split_cache = args.split_cache.strip()
    if not split_cache:
        split_cache = os.path.join(args.run_dir, f"split_seed{args.split_seed}.json")

    # class stats cache default
    class_stats_cache = args.class_stats_cache.strip()
    if not class_stats_cache:
        class_stats_cache = os.path.join(args.run_dir, "class_stats_train.json")

    # sampler cache default
    sampler_cache = args.sampler_cache.strip()
    if not sampler_cache:
        sampler_cache = os.path.join(args.run_dir, "sampler_weights.npy")

    sleep_classes = parse_int_list(args.sleep_classes)
    rare_classes = parse_int_list(args.rare_classes)

    # build pairs & split (solidified)
    pairs = build_pairs(base_dir=args.base_dir, mode=args.mode, images_subdir="images", labels_subdir="labels", strict_pairing=True)
    split = split_pairs(pairs=pairs, ratios=(0.8, 0.1, 0.1), seed=args.split_seed, split_cache_path=split_cache)

    # write split txt for readability
    for k in ["train", "val", "test"]:
        txt_path = os.path.join(args.run_dir, f"split_{k}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for ip, _ in split[k]:
                f.write(os.path.basename(ip) + "\n")

    # datasets
    dcfg_train = YRSDatasetConfig(base_dir=args.base_dir, mode=args.mode, augment=True, seed=42,
                                 in_channels=args.in_channels, num_classes=args.num_classes, ignore_index=None,
                                 remap_4class_from_6=True)
    dcfg_eval = YRSDatasetConfig(base_dir=args.base_dir, mode=args.mode, augment=False, seed=42,
                                in_channels=args.in_channels, num_classes=args.num_classes, ignore_index=None,
                                remap_4class_from_6=True)

    ds_train = YRS2020Dataset(dcfg_train, split["train"])
    ds_val = YRS2020Dataset(dcfg_eval, split["val"])
    ds_test = YRS2020Dataset(dcfg_eval, split["test"])

    # rare sampling (WeightedRandomSampler)
    if args.use_weighted_sampler:
        weights = build_sample_weights(split["train"],
                                       rare_classes=rare_classes,
                                       alpha=args.sampler_alpha,
                                       eps=args.sampler_eps,
                                       remap_4class_from_6=True,
                                       cache_path=sampler_cache)
        sampler = make_weighted_sampler(weights, num_samples=len(weights), replacement=True)
        train_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.batch, sampler=sampler,
                                                   num_workers=args.workers, pin_memory=True, drop_last=True)
        wmin, wmax, wmean = float(np.min(weights)), float(np.max(weights)), float(np.mean(weights))
        print(f"[Sampler] ENABLED rare_classes={rare_classes} alpha={args.sampler_alpha} eps={args.sampler_eps} "
              f"weight_range=[{wmin:.4f},{wmax:.4f}] mean={wmean:.4f} cache={sampler_cache}")
    else:
        train_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.batch, shuffle=True,
                                                   num_workers=args.workers, pin_memory=True, drop_last=True)
        print("[Sampler] OFF (shuffle=True)")

    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=args.batch, shuffle=False,
                                             num_workers=args.workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=args.batch, shuffle=False,
                                              num_workers=args.workers, pin_memory=True)

    # model
    if args.use_transformer:
        tcfg = TransformerConfig(
            use_bottleneck=(args.t1 or (not args.t1 and not args.t2)),
            use_global2local=(args.t2 or (not args.t1 and not args.t2)),
            d_model=args.d_model,
            depth_bottleneck=args.t1_depth,
            depth_global2local=args.t2_depth,
            num_heads=args.heads,
        )
        model = ResNet50UNetPP_Trans(in_channels=args.in_channels, num_classes=args.num_classes,
                                     base_channels=args.base_channels, encoder_pretrained=True,
                                     deep_supervision=args.deep_supervision, tcfg=tcfg).to(device)
    else:
        model = ResNet50UNetPP(in_channels=args.in_channels, num_classes=args.num_classes,
                               base_channels=args.base_channels, encoder_pretrained=True,
                               deep_supervision=args.deep_supervision).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # scheduler (must-do)
    use_plateau = (not args.no_plateau)
    scheduler = None
    if use_plateau:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            threshold=args.plateau_threshold,
            threshold_mode="abs",
            min_lr=args.plateau_min_lr,
            verbose=False,
        )
        print(f"[Scheduler] ReduceLROnPlateau ENABLED monitor=mIoU(present_exbg) "
              f"factor={args.plateau_factor} patience={args.plateau_patience} threshold={args.plateau_threshold} min_lr={args.plateau_min_lr}")
    else:
        print("[Scheduler] OFF")

    # AMP (PyTorch 1.x compatible)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    # auto class weights (must-do)
    class_counts = compute_train_class_stats(split["train"], num_classes=args.num_classes, remap_4class_from_6=True, cache_path=class_stats_cache)
    # auto class weights
    class_counts = compute_train_class_stats(
        split["train"],
        num_classes=args.num_classes,
        remap_4class_from_6=True,
        cache_path=class_stats_cache
    )

    beta_used = args.cw_beta
    if args.cw_mode == "effective_num" and getattr(args, "cw_beta_auto", False):
        from losses import suggest_beta_from_max_count
        beta_used = suggest_beta_from_max_count(
            int(class_counts.max()),
            scale=getattr(args, "cw_beta_scale", 1.0)
        )

    class_weights = build_class_weights_from_counts(
        class_counts=class_counts,
        mode=args.cw_mode,
        beta=beta_used,                # ✅ 关键：用 beta_used，不要用 args.cw_beta
        bg_w_min=args.bg_w_min,
        bg_w_max=args.bg_w_max,
        normalize=True,                # 如果你函数支持，建议保持
    )
   

    print(f"[ClassStats] counts(remap4)={class_counts.tolist()} cache={class_stats_cache}")
    print(f"[ClassWeights] mode={args.cw_mode} beta_used={beta_used} "
          f"(args_beta={args.cw_beta}, auto={args.cw_beta_auto}, scale={args.cw_beta_scale}) "
          f"bg_clamp=[{args.bg_w_min},{args.bg_w_max}] -> {class_weights.detach().cpu().numpy().tolist()}")


    # loss
    dice_ignore = sleep_classes[:]  # sleep 类完全忽略（不参与 dice/tversky 均值）
    
    if class_weights is not None:
        
        if not torch.is_tensor(class_weights):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        class_weights = class_weights.to(device=device, dtype=torch.float32, non_blocking=True)
    
    lcfg = ComboLossConfig(
        use_ce=args.use_ce, use_dice=args.use_dice, use_focal=args.use_focal,
        use_tversky=args.use_tversky, use_focal_tversky=args.use_focal_tversky,
        ce_weight=args.ce_w, dice_weight=args.dice_w,
        focal_weight=args.focal_w, focal_gamma=args.focal_gamma,
        tversky_weight=args.tversky_w, tv_alpha=args.tv_alpha, tv_beta=args.tv_beta,
        focal_tversky_weight=args.focal_tversky_w, ft_gamma=args.ft_gamma
    )
    criterion = ComboLoss(num_classes=args.num_classes, class_weights=class_weights, cfg=lcfg, dice_ignore_classes=dice_ignore)
    criterion = criterion.to(device)
    # logging
    tb = SummaryWriter(log_dir=os.path.join(args.run_dir, "tb"))
    csv_path = os.path.join(args.run_dir, "train_log.csv")

    # config for reproducibility
    cfg = {
        "data": {"base_dir": args.base_dir, "mode": args.mode, "seed": args.split_seed, "split_cache": split_cache},
        "model": {"num_classes": args.num_classes, "in_channels": args.in_channels, "deep_supervision": args.deep_supervision, "use_transformer": args.use_transformer},
        "train": {"epochs": args.epochs, "lr": args.lr, "wd": args.wd, "amp": args.amp, "resume": args.resume},
        "sched": {"enabled": use_plateau, "factor": args.plateau_factor, "patience": args.plateau_patience, "threshold": args.plateau_threshold, "min_lr": args.plateau_min_lr},
        "early_stop": {"enabled": bool(args.early_stop), "patience": args.es_patience, "min_delta": args.es_min_delta, "start_epoch": args.es_start_epoch},
        "loss": {
            "use_ce": args.use_ce, "use_dice": args.use_dice, "use_focal": args.use_focal,
            "use_tversky": args.use_tversky, "use_focal_tversky": args.use_focal_tversky,
            "cw_mode": args.cw_mode, "cw_beta": beta_used,
            "bg_w_min": args.bg_w_min, "bg_w_max": args.bg_w_max,
            "class_weights": class_weights.detach().cpu().numpy().tolist(),
        },
        "sampler": {"enabled": bool(args.use_weighted_sampler), "rare_classes": rare_classes, "alpha": args.sampler_alpha, "eps": args.sampler_eps, "cache": sampler_cache},
"paper_outputs": {
    "enabled": (not args.no_paper_outputs),
    "export_confusion": True,
    "export_perclass": True,
    "export_error_breakdown": True,
    "class_names": _parse_class_names(args.num_classes, args.paper_class_names),
    "hard_cases": {
        "enabled": bool(args.export_hard_cases),
        "k": int(args.hard_cases_k),
        "target_class": int(args.hard_cases_class),
        "include_no_gt": bool(args.hard_cases_include_no_gt),
        "save_image": bool(args.hard_save_image),
    }
},

    }
    with open(os.path.join(args.run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    write_innovations(args.run_dir, cfg)

    # CSV header
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "train_loss",
            "val_acc",
            "val_mIoU_all", "val_mIoU_present", "val_mIoU_exbg", "val_mIoU_present_exbg",
            "val_mF1_all",  "val_mF1_present",  "val_mF1_exbg",  "val_mF1_present_exbg",
            "lr", "lr_changed", "lr_old", "lr_new",
            "loss_ce", "loss_dice", "loss_focal", "loss_tversky", "loss_focal_tversky",
            "present_gt_classes", "present_gt_exbg_classes",
            "class_weights", "class_counts",
            "sleep_classes",
            "split_cache"
        ])

    ckpt_last = os.path.join(args.run_dir, "ckpt", "last.pth")
    ckpt_best = os.path.join(args.run_dir, "ckpt", "best.pth")

    start_epoch = 1
    best_miou = -1.0

    if args.resume:
        start_epoch, best_miou = try_resume(model, optimizer, scaler, ckpt_last, device, scheduler=scheduler)
        print(f"[Resume] start_epoch={start_epoch} best(mIoU_present_exbg)={best_miou:.6f}")

    print(f"设备 device={device} | train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")
    print(f"RunDir={args.run_dir}")
    print(f"SplitCache={'LOAD' if os.path.exists(split_cache) else 'GEN'} path={split_cache}")

    # early stopping object
    es = EarlyStopping(patience=args.es_patience, min_delta=args.es_min_delta, start_epoch=args.es_start_epoch) if args.early_stop else None
    if es is not None:
        print(f"[EarlyStop] ENABLED monitor=mIoU(present_exbg) patience={args.es_patience} min_delta={args.es_min_delta} start_epoch={args.es_start_epoch}")
    else:
        print("[EarlyStop] OFF")

    # -------------------------
    # Training Loop
    # -------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_logs = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                                                 amp=args.amp, deep_supervision=args.deep_supervision)

        val_res = eval_one_epoch(model, val_loader, device, num_classes=args.num_classes,
                                 bg_index=args.bg_index, sleep_classes=sleep_classes,
                                 ignore_sleep_in_macro=args.ignore_sleep_in_macro,
                                 save_vis_dir=os.path.join(args.run_dir, "vis"),
                                 vis_max_items=4, epoch=epoch,
                                 deep_supervision=args.deep_supervision)

        m = val_res.macro
        metric_main = float(m.miou_macro_present_gt_exclude_bg)  # present_exbg

        # scheduler step + LR change log
        lr_old = float(optimizer.param_groups[0]["lr"])
        lr_changed = 0
        lr_new = lr_old
        if scheduler is not None:
            scheduler.step(metric_main)
            lr_new = float(optimizer.param_groups[0]["lr"])
            if abs(lr_new - lr_old) > 1e-12:
                lr_changed = 1
                print(f"[LR] Plateau triggered: lr {lr_old:.6e} -> {lr_new:.6e} (monitor mIoU(present_exbg)={metric_main:.6f})")

        # TensorBoard
        tb.add_scalar("loss/train_total", train_loss, epoch)
        tb.add_scalar("val/pixel_acc", val_res.pixel_acc, epoch)
        tb.add_scalar("val/mIoU/present_exbg", metric_main, epoch)
        tb.add_scalar("lr", lr_new, epoch)

        # also log other macros
        tb.add_scalar("val/mIoU/macro_all", m.miou_macro_all, epoch)
        tb.add_scalar("val/mIoU/macro_present_gt", m.miou_macro_present_gt, epoch)
        tb.add_scalar("val/mIoU/macro_exclude_bg", m.miou_macro_exclude_bg, epoch)

        tb.add_scalar("val/mF1/macro_all", m.mf1_macro_all, epoch)
        tb.add_scalar("val/mF1/macro_present_gt", m.mf1_macro_present_gt, epoch)
        tb.add_scalar("val/mF1/macro_exclude_bg", m.mf1_macro_exclude_bg, epoch)
        tb.add_scalar("val/mF1/present_exbg", m.mf1_macro_present_gt_exclude_bg, epoch)

        for k, v in train_logs.items():
            tb.add_scalar(f"loss/{k}", float(v), epoch)

        # CSV
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                epoch, train_loss,
                val_res.pixel_acc,
                m.miou_macro_all, m.miou_macro_present_gt, m.miou_macro_exclude_bg, metric_main,
                m.mf1_macro_all,  m.mf1_macro_present_gt,  m.mf1_macro_exclude_bg,  m.mf1_macro_present_gt_exclude_bg,
                lr_new, lr_changed, lr_old, lr_new,
                train_logs.get("loss_ce", 0.0), train_logs.get("loss_dice", 0.0),
                train_logs.get("loss_focal", 0.0), train_logs.get("loss_tversky", 0.0), train_logs.get("loss_focal_tversky", 0.0),
                m.present_gt_classes, m.present_gt_exclude_bg_classes,
                class_weights.detach().cpu().numpy().tolist(),
                class_counts.tolist(),
                sleep_classes,
                split_cache
            ])

        # console summary
        print(f"[Epoch {epoch:03d}] loss={train_loss:.6f} | val acc={val_res.pixel_acc:.6f} | "
              f"val mIoU(present_exbg)={metric_main:.6f} | lr={lr_new:.3e}")

        print(format_macro_summary(val_res, ignore_sleep_in_macro=args.ignore_sleep_in_macro))
        print(format_perclass_table(val_res, num_classes=args.num_classes))

        # per-class csv
        save_perclass_csv(os.path.join(args.run_dir, "tables", f"val_perclass_ep{epoch:03d}.csv"),
                          val_res, num_classes=args.num_classes)

        # save last (always)
        save_checkpoint(ckpt_last, {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_miou": best_miou,
            "config": cfg
        })

        # save best by present_exbg
        if metric_main > best_miou:
            best_miou = metric_main
            save_checkpoint(ckpt_best, {
                "epoch": epoch,
                "model": model.state_dict(),
                "best_miou": best_miou,
                "config": cfg
            })
            print(f"  ✅ New best mIoU(present_exbg)={best_miou:.6f} -> saved best.pth")

        # early stopping
        if es is not None:
            stop, reason = es.step(epoch, metric_main)
            print(f"[EarlyStop] {reason} (best={es.best:.6f})")
            if stop:
                print(f"🛑 Early stopping triggered at epoch={epoch}. Reason: {reason}. Best={es.best:.6f}")
                # last 已保存
                break

    # -------------------------
    # Test with BEST
    # -------------------------
    print("\n=== Test with BEST checkpoint ===")
    if os.path.exists(ckpt_best):
        load_msg = load_model_weights_best(ckpt_best, model, device)
        print(f"[Load best] {load_msg}")
    else:
        print("[WARN] best.pth not found, using current model weights.")

    test_res = eval_one_epoch(model, test_loader, device, num_classes=args.num_classes,
                              bg_index=args.bg_index, sleep_classes=sleep_classes,
                              ignore_sleep_in_macro=args.ignore_sleep_in_macro,
                              save_vis_dir=os.path.join(args.run_dir, "vis_test"),
                              vis_max_items=8, epoch=999,
                              deep_supervision=args.deep_supervision)
    
    with open(os.path.join(args.run_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "pixel_acc": test_res.pixel_acc,
            "macro": asdict(test_res.macro),
            "per_class": {
                "support": test_res.per_class.support.tolist(),
                "iou": test_res.per_class.iou.tolist(),
                "f1": test_res.per_class.f1.tolist(),
                "precision": test_res.per_class.precision.tolist(),
                "recall": test_res.per_class.recall.tolist(),
            },
            "conf_mat": test_res.conf_mat.tolist()
        }, f, ensure_ascii=False, indent=2)

    save_perclass_csv(os.path.join(args.run_dir, "tables", "test_perclass.csv"), test_res, num_classes=args.num_classes)
    if paper_outputs_enabled:
        class_names = _parse_class_names(args.num_classes, args.paper_class_names)

        export_confusion_matrices(args.run_dir, test_res.conf_mat, class_names=class_names)
        export_test_perclass_csv(args.run_dir, test_res.per_class, class_names=class_names)
        export_error_breakdown(
            args.run_dir, test_res.conf_mat,
            class_names=class_names,
            focus_class=args.hard_cases_class
        )

        if args.export_hard_cases:
            export_hard_cases(
                model=model,
                loader=test_loader,
                device=device,
                run_dir=args.run_dir,
                num_classes=args.num_classes,
                target_class=args.hard_cases_class,
                top_k=args.hard_cases_k,
                include_no_gt=args.hard_cases_include_no_gt,
                save_image=args.hard_save_image,
            )

        print("[PaperOutputs] Exported confusion/perclass/error_breakdown" +
            (" + hard_cases" if args.export_hard_cases else ""))
    else:
        print("[PaperOutputs] Disabled by --no_paper_outputs")

# -------------------------
# Paper-level exports (post TEST)
# -------------------------
# if not args.no_paper_outputs:
#     class_names = _parse_class_names(args.num_classes, args.paper_class_names)
#     export_confusion_matrices(args.run_dir, test_res.conf_mat, class_names=class_names)
#     export_test_perclass_csv(args.run_dir, test_res.per_class, class_names=class_names)
#     export_error_breakdown(args.run_dir, test_res.conf_mat, class_names=class_names, focus_class=args.hard_cases_class)

#     if args.export_hard_cases:
#         export_hard_cases(
#             model=model,
#             loader=test_loader,
#             device=device,
#             run_dir=args.run_dir,
#             num_classes=args.num_classes,
#             target_class=args.hard_cases_class,
#             top_k=args.hard_cases_k,
#             include_no_gt=args.hard_cases_include_no_gt,
#             save_image=args.hard_save_image,
#         )
#     print("[PaperOutputs] Exported confusion/perclass/error_breakdown" + (" + hard_cases" if args.export_hard_cases else ""))
# else:
#     print("[PaperOutputs] Disabled by --no_paper_outputs")


#     tm = test_res.macro
#     print(f"TEST DONE: acc={test_res.pixel_acc:.6f} | "
#           f"mIoU(present_exbg)={tm.miou_macro_present_gt_exclude_bg:.6f} | "
#           f"mF1(present_exbg)={tm.mf1_macro_present_gt_exclude_bg:.6f}")
#     print(format_macro_summary(test_res, ignore_sleep_in_macro=args.ignore_sleep_in_macro))
#     print(format_perclass_table(test_res, num_classes=args.num_classes))

#     tb.close()


if __name__ == "__main__":
    main()
