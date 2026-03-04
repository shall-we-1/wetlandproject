"""
checkpointing.py (PyTorch 1.x/2.x compatible)
=============================================

- Resume 需要完整 checkpoint（model/optimizer/scaler/scheduler）
- PyTorch>=2.x 可用 weights_only 参数避免 FutureWarning
- PyTorch 1.x 不支持 weights_only：自动忽略

本文件提供：
- torch_load(): 统一处理 weights_only
- save_checkpoint()
- try_resume(): 读取 last.pth，恢复 model/optimizer/scaler/scheduler 状态
"""

from __future__ import annotations

import os
import inspect
import torch


def torch_load(path: str, map_location="cpu", weights_only=None):
    """torch.load 包装：若当前版本支持 weights_only，则传入；否则忽略。"""
    try:
        sig = inspect.signature(torch.load)
        if weights_only is not None and "weights_only" in sig.parameters:
            return torch.load(path, map_location=map_location, weights_only=weights_only)
    except Exception:
        pass
    return torch.load(path, map_location=map_location)


def save_checkpoint(path: str, state: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def try_resume(model, optimizer, scaler, ckpt_path: str, device, scheduler=None):
    """
    返回：start_epoch, best_miou
    - scheduler 若传入则尝试恢复 scheduler 状态（关键：ReduceLROnPlateau 必须恢复）
    """
    if not ckpt_path or (not os.path.exists(ckpt_path)):
        return 1, -1.0

    ckpt = torch_load(ckpt_path, map_location=device, weights_only=False)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    if scaler is not None and ckpt.get("scaler", None) is not None:
        scaler.load_state_dict(ckpt["scaler"])

    if scheduler is not None and ckpt.get("scheduler", None) is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception as e:
            print(f"[WARN] scheduler.load_state_dict failed: {type(e).__name__}: {e}")

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_miou = float(ckpt.get("best_miou", -1.0))
    return start_epoch, best_miou
