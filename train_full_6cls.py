"""
train_full.py (engineering-ready + metrics protocols + sleep classes)
=====================================================================

本文件实现你要求的 A~E：
A) metrics 使用 np.divide(out, where) => 不再出现 invalid value encountered in divide
B) val/test 同时输出 4 套宏均值口径（mIoU/mF1），并打印参与类列表
C) sleep_classes：
   - loss: weight=0（CE/Focal），Dice 完全忽略这些类（不参与梯度）
   - macro: 可选择忽略 sleep_classes（默认忽略）
D) torch.load FutureWarning：
   - resume: torch.load(weights_only=False)（checkpointing.py）
   - test load best: 优先 weights_only=True，失败再 fallback
   - 同时兼容旧版 torch：如果不支持 weights_only 参数，会自动降级
E) 输出：console + csv + tensorboard + json + per-class csv + vis png + INNOVATIONS.md

依赖：
pip install torch torchvision rasterio numpy pillow tensorboard
"""

from __future__ import annotations

import os
import csv
import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Dict, Any, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter

from yrs2020_dataset_split import YRSDatasetConfig, SplitConfig, build_pairs, split_pairs, YRS2020Dataset
from losses import build_class_weights, ComboLoss, ComboLossConfig
from metrics import ConfusionMatrixMeter, format_perclass_table, format_macro_summary
from checkpointing import save_checkpoint, try_resume
from viz_utils import save_pred_grid
from sampler_utils import build_sample_weights, make_weighted_sampler

# models
from seg_unetpp_r50 import ResNet50UNetPP
from seg_unetpp_r50_trans import ResNet50UNetPP_Trans, TransformerConfig


def _now():
    return time.strftime("%Y%m%d_%H%M%S")


def parse_int_list(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    out: List[int] = []
    for p in parts:
        out.append(int(p))
    return sorted(list(dict.fromkeys(out)))


# -------------------------
# AMP compatibility helpers
# -------------------------
def make_grad_scaler(enabled: bool) -> torch.cuda.amp.GradScaler:
    """
    兼容新旧 PyTorch 的 GradScaler：
    - 新版：torch.amp.GradScaler("cuda", enabled=...)
    - 旧版：torch.cuda.amp.GradScaler(enabled=...)
    注意：即便 enabled=False 也返回一个“禁用”的 scaler，训练循环无需写 if/else。
    """
    enabled = bool(enabled and torch.cuda.is_available())
    # Prefer torch.amp.GradScaler if exists
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)  # type: ignore[attr-defined]
        except TypeError:
            # some versions use keyword device_type
            try:
                return torch.amp.GradScaler(device_type="cuda", enabled=enabled)  # type: ignore[attr-defined]
            except Exception:
                pass
    # Fallback
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(enabled: bool):
    """
    兼容新旧 PyTorch 的 autocast：
    - 新版：torch.amp.autocast("cuda", enabled=...)
    - 中版：torch.autocast("cuda", enabled=...)
    - 旧版：torch.cuda.amp.autocast(enabled=...)
    若 disabled -> nullcontext()
    """
    enabled = bool(enabled and torch.cuda.is_available())
    if not enabled:
        return nullcontext()

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        try:
            return torch.amp.autocast("cuda", enabled=True)  # type: ignore[attr-defined]
        except TypeError:
            return torch.amp.autocast(device_type="cuda", enabled=True)  # type: ignore[attr-defined]

    if hasattr(torch, "autocast"):
        try:
            return torch.autocast("cuda", enabled=True)
        except TypeError:
            return torch.autocast(device_type="cuda", enabled=True)

    return torch.cuda.amp.autocast(enabled=True)


def torch_load_compat(path: str, map_location=None, weights_only: Optional[bool] = None):
    """
    兼容旧版 torch.load 不支持 weights_only 参数的情况：
    - 先尝试 torch.load(..., weights_only=xxx)
    - 如果 TypeError（不支持该参数），就降级为 torch.load(...) 不带 weights_only
    """
    kwargs = {}
    if map_location is not None:
        kwargs["map_location"] = map_location

    if weights_only is None:
        return torch.load(path, **kwargs)

    try:
        return torch.load(path, **kwargs, weights_only=weights_only)
    except TypeError:
        return torch.load(path, **kwargs)


# -------------------------
# Innovations writer
# -------------------------
def write_innovations(run_dir: str, cfg: Dict[str, Any]):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "INNOVATIONS.md")
    lines = []
    lines.append("# Innovations used in this run\n")
    lines.append("> 自动生成：记录本次实验启用的模块/策略（用于论文创新点与消融实验说明）\n\n")
    lines.append("## Model\n")
    lines.append(f"- Head classes: {cfg['model']['num_classes']} (head不变，不重映射mask)\n")
    lines.append(f"- Backbone: ResNet50 (multi-channel conv1 adapted)\n")
    lines.append(f"- Decoder: UNet++ (nested skip)\n")
    if cfg["model"]["use_transformer"]:
        t = cfg["model"]["transformer"]
        lines.append(f"- Transformer T1 bottleneck global: {t['use_bottleneck']} depth={t['depth_bottleneck']} d_model={t['d_model']} heads={t['num_heads']}\n")
        lines.append(f"- Transformer T2 global->local cross-attn: {t['use_global2local']} depth={t['depth_global2local']} d_model={t['d_model']} heads={t['num_heads']}\n")
    else:
        lines.append("- Transformer: OFF\n")
    lines.append(f"- Deep Supervision: {cfg['model']['deep_supervision']}\n\n")

    lines.append("## Training / Imbalance\n")
    lines.append(f"- Split: on-the-fly random ratios={cfg['data']['ratios']} seed={cfg['data']['seed']}\n")
    lines.append(f"- Ignore Index: None\n")
    lines.append(f"- Sleep classes: {cfg['data']['sleep_classes']} (loss权重置0 + dice忽略; macro可忽略)\n")
    lines.append(f"- Loss: ComboLoss CE={cfg['loss']['use_ce']} Dice={cfg['loss']['use_dice']} Focal={cfg['loss']['use_focal']}\n")
    lines.append(f"- Class Weights: bg(class{cfg['data']['bg_index']})={cfg['loss']['bg_weight']} others=1.0 sleep=0\n")
    lines.append(f"- WeightedRandomSampler: {cfg['data']['use_weighted_sampler']} alpha={cfg['data']['sampler_alpha']}\n\n")

    lines.append("## Metrics Protocols\n")
    lines.append("- macro_all / macro_present_gt / macro_exclude_bg / macro_present_gt_exclude_bg\n")
    lines.append(f"- bg_index={cfg['data']['bg_index']} ignore_sleep_in_macro={cfg['metrics']['ignore_sleep_in_macro']}\n\n")

    lines.append("## Engineering\n")
    lines.append(f"- AMP: {cfg['train']['amp']}\n")
    lines.append(f"- Checkpoint: last.pth + best.pth (best by mIoU macro_present_gt_exclude_bg)\n")
    lines.append(f"- Resume: {cfg['train']['resume']}\n")
    lines.append(f"- Logs: console + csv + tensorboard\n")
    lines.append(f"- Visualization: save GT/PRED png each epoch\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp: bool, deep_supervision: bool):
    model.train()
    total = 0.0
    n = 0
    log_accum = {"loss_total": 0.0, "loss_ce": 0.0, "loss_dice": 0.0, "loss_focal": 0.0}

    amp_enabled = bool(amp and device.type == "cuda")

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx(amp_enabled):
            out = model(img)

            if deep_supervision and isinstance(out, list):
                # deep supervision: weighted sum
                weights = [0.1, 0.2, 0.3, 0.4]
                loss_sum = img.new_tensor(0.0)
                logs_sum = {k: 0.0 for k in log_accum.keys()}
                for o, w in zip(out, weights):
                    loss, logs = criterion(o, msk)
                    loss_sum = loss_sum + float(w) * loss
                    for k in logs_sum:
                        if k in logs:
                            logs_sum[k] += float(w) * float(logs[k])
                loss = loss_sum
                logs = logs_sum
            else:
                if isinstance(out, list):
                    out = out[-1]
                loss, logs = criterion(out, msk)

        # scaler disabled 时会自动退化为普通 backward/step
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += float(loss.detach().cpu().item())
        n += 1
        for k in log_accum:
            if k in logs:
                log_accum[k] += float(logs[k])

    avg = total / max(n, 1)
    for k in log_accum:
        log_accum[k] = log_accum[k] / max(n, 1)
    return avg, log_accum


@torch.no_grad()
def eval_one_epoch(model, loader, device, num_classes: int,
                   bg_index: int,
                   sleep_classes: List[int],
                   ignore_sleep_in_macro: bool,
                   save_vis_dir: str = None, vis_max_items: int = 4, epoch: int = 0,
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

        pred = torch.argmax(out, dim=1)  # (N,H,W)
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
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "support", "iou", "f1", "precision", "recall"])
        for c in range(num_classes):
            w.writerow([c, int(pc.support[c]), float(pc.iou[c]), float(pc.f1[c]), float(pc.precision[c]), float(pc.recall[c])])


def load_model_weights_best(best_path: str, model, device):
    """
    D) 清理 FutureWarning：优先 weights_only=True 加载模型权重；失败则 fallback。
    兼容两类保存格式：
    - {"model": state_dict, ...}
    - 直接就是 state_dict
    同时兼容旧版 torch 不支持 weights_only 参数：会自动降级。
    """
    if not os.path.exists(best_path):
        raise FileNotFoundError(best_path)

    # try weights_only=True
    try:
        obj = torch_load_compat(best_path, map_location=device, weights_only=True)
        if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            model.load_state_dict(obj["model"])
            return "weights_only=True, key=model"
        if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
            model.load_state_dict(obj)
            return "weights_only=True, state_dict"
        raise RuntimeError("weights_only=True loaded object not recognized")
    except Exception as e1:
        # fallback full
        obj = torch_load_compat(best_path, map_location=device, weights_only=False)
        if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            model.load_state_dict(obj["model"])
            return f"fallback weights_only=False, key=model (reason: {type(e1).__name__})"
        if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
            model.load_state_dict(obj)
            return f"fallback weights_only=False, state_dict (reason: {type(e1).__name__})"
        raise


def main():
    import argparse
    ap = argparse.ArgumentParser()

    # data
    ap.add_argument("--base_dir", default=os.environ.get("YRS_BASE", r"/root/autodl-tmp/project"))
    ap.add_argument("--mode", default=os.environ.get("YRS_MODE", "data_final"))  # data_final/data_debug
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--split_cache", default=os.environ.get("YRS_SPLIT_CACHE", ""))  # optional

    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--use_weighted_sampler", action="store_true")
    ap.add_argument("--sampler_alpha", type=float, default=10.0)
    ap.add_argument("--sampler_cache", default="")  # optional npy path

    # classes
    ap.add_argument("--num_classes", type=int, default=6)
    ap.add_argument("--bg_index", type=int, default=0)
    ap.add_argument("--sleep_classes", default="", help='e.g. "2,4,5"')
    ap.add_argument("--ignore_sleep_in_macro", action="store_true", help="macro均值时忽略 sleep classes (default on)")
    ap.set_defaults(ignore_sleep_in_macro=True)

    # model
    ap.add_argument("--in_channels", type=int, default=6)
    ap.add_argument("--base_channels", type=int, default=64)
    ap.add_argument("--deep_supervision", action="store_true")
    ap.add_argument("--use_transformer", action="store_true")
    ap.add_argument("--t1", action="store_true", help="use bottleneck transformer")
    ap.add_argument("--t2", action="store_true", help="use global->local cross attention")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--t1_depth", type=int, default=2)
    ap.add_argument("--t2_depth", type=int, default=1)
    ap.add_argument("--heads", type=int, default=8)

    # train
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run_dir", default=os.path.join("runs", f"exp_{_now()}"))

    # loss
    ap.add_argument("--bg_weight", type=float, default=0.1)
    ap.add_argument("--use_ce", action="store_true")
    ap.add_argument("--use_dice", action="store_true")
    ap.add_argument("--use_focal", action="store_true")
    ap.add_argument("--ce_w", type=float, default=1.0)
    ap.add_argument("--dice_w", type=float, default=0.5)
    ap.add_argument("--focal_w", type=float, default=0.5)
    ap.add_argument("--focal_gamma", type=float, default=2.0)

    args = ap.parse_args()

    # defaults: CE+Dice recommended
    if not (args.use_ce or args.use_dice or args.use_focal):
        args.use_ce = True
        args.use_dice = True

    sleep_classes = parse_int_list(args.sleep_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "vis"), exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "tables"), exist_ok=True)

    # save config snapshot
    cfg = {
        "data": {
            "base_dir": args.base_dir, "mode": args.mode,
            "ratios": (0.8, 0.1, 0.1),
            "seed": args.split_seed,
            "split_cache": args.split_cache,
            "use_weighted_sampler": args.use_weighted_sampler,
            "sampler_alpha": args.sampler_alpha,
            "bg_index": args.bg_index,
            "sleep_classes": sleep_classes
        },
        "metrics": {"ignore_sleep_in_macro": args.ignore_sleep_in_macro},
        "model": {
            "in_channels": args.in_channels, "num_classes": args.num_classes,
            "base_channels": args.base_channels,
            "deep_supervision": args.deep_supervision,
            "use_transformer": args.use_transformer,
            "transformer": {
                "use_bottleneck": (args.t1 or (args.use_transformer and not args.t2 and not args.t1)),
                "use_global2local": (args.t2 or (args.use_transformer and not args.t2 and not args.t1)),
                "d_model": args.d_model,
                "depth_bottleneck": args.t1_depth,
                "depth_global2local": args.t2_depth,
                "num_heads": args.heads,
            }
        },
        "train": {"epochs": args.epochs, "lr": args.lr, "wd": args.wd, "amp": args.amp, "resume": args.resume},
        "loss": {
            "bg_weight": args.bg_weight,
            "use_ce": args.use_ce, "use_dice": args.use_dice, "use_focal": args.use_focal,
            "ce_w": args.ce_w, "dice_w": args.dice_w, "focal_w": args.focal_w, "focal_gamma": args.focal_gamma
        }
    }
    with open(os.path.join(args.run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    write_innovations(args.run_dir, cfg)

    # build pairs & split (flat structure)
    pairs = build_pairs(base_dir=args.base_dir, mode=args.mode, images_subdir="images", labels_subdir="labels", strict_pairing=True)
    split = split_pairs(
        pairs=pairs,
        ratios=(0.8, 0.1, 0.1),
        seed=args.split_seed,
        split_cache_path=(args.split_cache if args.split_cache else None)
    )

    # dataset configs (num_classes uses args.num_classes; ignore_index=None)
    dcfg_train = YRSDatasetConfig(base_dir=args.base_dir, mode=args.mode, augment=True, seed=42,
                                 in_channels=args.in_channels, num_classes=args.num_classes, ignore_index=None)
    dcfg_eval = YRSDatasetConfig(base_dir=args.base_dir, mode=args.mode, augment=False, seed=42,
                                in_channels=args.in_channels, num_classes=args.num_classes, ignore_index=None)

    ds_train = YRS2020Dataset(dcfg_train, split["train"])
    ds_val = YRS2020Dataset(dcfg_eval, split["val"])
    ds_test = YRS2020Dataset(dcfg_eval, split["test"])

    # sampler
    if args.use_weighted_sampler:
        sampler_cache = args.sampler_cache if args.sampler_cache else os.path.join(args.run_dir, "sampler", "weights.npy")
        weights = build_sample_weights(split["train"], bg_index=args.bg_index, alpha=args.sampler_alpha, cache_path=sampler_cache)
        sampler = make_weighted_sampler(weights, num_samples=len(weights), replacement=True)
        train_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                                                   pin_memory=True, drop_last=True)
    else:
        train_loader = torch.utils.data.DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                                   pin_memory=True, drop_last=True)

    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    # model
    if args.use_transformer:
        tcfg = TransformerConfig(
            use_bottleneck=cfg["model"]["transformer"]["use_bottleneck"],
            use_global2local=cfg["model"]["transformer"]["use_global2local"],
            d_model=args.d_model,
            depth_bottleneck=args.t1_depth,
            depth_global2local=args.t2_depth,
            num_heads=args.heads
        )
        model = ResNet50UNetPP_Trans(
            in_channels=args.in_channels, num_classes=args.num_classes,
            base_channels=args.base_channels,
            encoder_pretrained=True,
            deep_supervision=args.deep_supervision,
            tcfg=tcfg
        ).to(device)
    else:
        model = ResNet50UNetPP(
            in_channels=args.in_channels, num_classes=args.num_classes,
            base_channels=args.base_channels,
            encoder_pretrained=True,
            deep_supervision=args.deep_supervision
        ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # AMP scaler (compatible)
    scaler = make_grad_scaler(enabled=(args.amp and device.type == "cuda"))

    # loss weights (sleep classes weight=0)
    class_w = build_class_weights(
        num_classes=args.num_classes,
        bg_index=args.bg_index,
        bg_weight=args.bg_weight,
        other_weight=1.0,
        sleep_classes=sleep_classes,
        device=device
    )

    # dice ignore classes: sleep_classes (严格不参与梯度)
    dice_ignore = sleep_classes[:]
    lcfg = ComboLossConfig(
        use_ce=args.use_ce, use_dice=args.use_dice, use_focal=args.use_focal,
        ce_weight=args.ce_w, dice_weight=args.dice_w, focal_weight=args.focal_w,
        focal_gamma=args.focal_gamma
    )
    criterion = ComboLoss(num_classes=args.num_classes, class_weights=class_w, cfg=lcfg, dice_ignore_classes=dice_ignore)

    # logging
    tb = SummaryWriter(log_dir=os.path.join(args.run_dir, "tb"))
    csv_path = os.path.join(args.run_dir, "train_log.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "train_loss",
            "val_acc",
            "val_mIoU_all", "val_mIoU_present", "val_mIoU_exbg", "val_mIoU_present_exbg",
            "val_mF1_all",  "val_mF1_present",  "val_mF1_exbg",  "val_mF1_present_exbg",
            "lr", "loss_ce", "loss_dice", "loss_focal",
            "present_gt_classes", "present_gt_exbg_classes", "sleep_classes"
        ])

    # resume
    ckpt_last = os.path.join(args.run_dir, "ckpt", "last.pth")
    ckpt_best = os.path.join(args.run_dir, "ckpt", "best.pth")
    start_epoch = 1
    best_miou = -1.0
    if args.resume:
        start_epoch, best_miou = try_resume(model, optimizer, scaler, ckpt_last, device)
        print(f"[Resume] start_epoch={start_epoch} best(mIoU_present_gt_exbg)={best_miou:.6f}")

    print(f"设备 device={device} | 训练样本 train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")
    print(f"RunDir={args.run_dir}")
    print(f"num_classes={args.num_classes} bg_index={args.bg_index} sleep_classes={sleep_classes}")
    print("开始训练 / Start training ...")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_logs = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            amp=args.amp, deep_supervision=args.deep_supervision
        )

        val_res = eval_one_epoch(
            model, val_loader, device, num_classes=args.num_classes,
            bg_index=args.bg_index, sleep_classes=sleep_classes,
            ignore_sleep_in_macro=args.ignore_sleep_in_macro,
            save_vis_dir=os.path.join(args.run_dir, "vis"),
            vis_max_items=4, epoch=epoch,
            deep_supervision=args.deep_supervision
        )

        m = val_res.macro

        # TB
        tb.add_scalar("loss/train_total", train_loss, epoch)
        tb.add_scalar("val/pixel_acc", val_res.pixel_acc, epoch)

        tb.add_scalar("val/mIoU/macro_all", m.miou_macro_all, epoch)
        tb.add_scalar("val/mIoU/macro_present_gt", m.miou_macro_present_gt, epoch)
        tb.add_scalar("val/mIoU/macro_exclude_bg", m.miou_macro_exclude_bg, epoch)
        tb.add_scalar("val/mIoU/macro_present_gt_exclude_bg", m.miou_macro_present_gt_exclude_bg, epoch)

        tb.add_scalar("val/mF1/macro_all", m.mf1_macro_all, epoch)
        tb.add_scalar("val/mF1/macro_present_gt", m.mf1_macro_present_gt, epoch)
        tb.add_scalar("val/mF1/macro_exclude_bg", m.mf1_macro_exclude_bg, epoch)
        tb.add_scalar("val/mF1/macro_present_gt_exclude_bg", m.mf1_macro_present_gt_exclude_bg, epoch)

        tb.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        tb.add_scalar("loss/train_ce", train_logs.get("loss_ce", 0.0), epoch)
        tb.add_scalar("loss/train_dice", train_logs.get("loss_dice", 0.0), epoch)
        tb.add_scalar("loss/train_focal", train_logs.get("loss_focal", 0.0), epoch)

        # CSV
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                epoch, train_loss,
                val_res.pixel_acc,
                m.miou_macro_all, m.miou_macro_present_gt, m.miou_macro_exclude_bg, m.miou_macro_present_gt_exclude_bg,
                m.mf1_macro_all,  m.mf1_macro_present_gt,  m.mf1_macro_exclude_bg,  m.mf1_macro_present_gt_exclude_bg,
                optimizer.param_groups[0]["lr"],
                train_logs.get("loss_ce", 0.0), train_logs.get("loss_dice", 0.0), train_logs.get("loss_focal", 0.0),
                m.present_gt_classes, m.present_gt_exclude_bg_classes, sleep_classes
            ])

        # Print main log (推荐主指标：present_gt_exclude_bg)
        print(f"[Epoch {epoch:03d}] loss={train_loss:.6f} | val acc={val_res.pixel_acc:.6f} | "
              f"val mIoU(present_exbg)={m.miou_macro_present_gt_exclude_bg:.6f} | "
              f"val mF1(present_exbg)={m.mf1_macro_present_gt_exclude_bg:.6f}")

        # Print multi-protocol summary + per-class table
        print(format_macro_summary(val_res, ignore_sleep_in_macro=args.ignore_sleep_in_macro))
        print(format_perclass_table(val_res, num_classes=args.num_classes))

        # Save per-class table CSV
        save_perclass_csv(os.path.join(args.run_dir, "tables", f"val_perclass_ep{epoch:03d}.csv"),
                          val_res, num_classes=args.num_classes)

        # Checkpoint last
        save_checkpoint(ckpt_last, {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_miou": best_miou,
            "config": cfg
        })

        # Best by mIoU_present_gt_exclude_bg (更合理的汇报口径)
        if m.miou_macro_present_gt_exclude_bg > best_miou:
            best_miou = m.miou_macro_present_gt_exclude_bg
            save_checkpoint(ckpt_best, {
                "epoch": epoch,
                "model": model.state_dict(),
                "best_miou": best_miou,
                "config": cfg,
                "val_metrics": {
                    "pixel_acc": val_res.pixel_acc,
                    "macro": asdict(val_res.macro),
                    "per_class": {
                        "support": val_res.per_class.support.tolist(),
                        "iou": val_res.per_class.iou.tolist(),
                        "f1": val_res.per_class.f1.tolist(),
                        "precision": val_res.per_class.precision.tolist(),
                        "recall": val_res.per_class.recall.tolist(),
                    },
                    "conf_mat": val_res.conf_mat.tolist()
                }
            })
            print(f"  ✅ New best mIoU(present_exbg)={best_miou:.6f} -> saved best.pth")

    # final test with best
    print("\n=== Test with BEST checkpoint ===")
    load_msg = "N/A"
    if os.path.exists(ckpt_best):
        load_msg = load_model_weights_best(ckpt_best, model, device)
    print(f"[Load best] {load_msg}")

    test_res = eval_one_epoch(
        model, test_loader, device, num_classes=args.num_classes,
        bg_index=args.bg_index, sleep_classes=sleep_classes,
        ignore_sleep_in_macro=args.ignore_sleep_in_macro,
        save_vis_dir=os.path.join(args.run_dir, "vis_test"),
        vis_max_items=8, epoch=999,
        deep_supervision=args.deep_supervision
    )

    # save test metrics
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

    tm = test_res.macro
    print(f"TEST DONE: acc={test_res.pixel_acc:.6f} | "
          f"mIoU(present_exbg)={tm.miou_macro_present_gt_exclude_bg:.6f} | "
          f"mF1(present_exbg)={tm.mf1_macro_present_gt_exclude_bg:.6f}")
    print(format_macro_summary(test_res, ignore_sleep_in_macro=args.ignore_sleep_in_macro))
    print(format_perclass_table(test_res, num_classes=args.num_classes))

    tb.close()


if __name__ == "__main__":
    main()
