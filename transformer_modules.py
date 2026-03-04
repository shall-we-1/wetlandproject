"""
Transformer modules for segmentation (bottleneck + global-to-local cross attention)
==================================================================================

设计目标（面向你的湿地任务）：
- T1: BottleneckGlobalTransformer：在最深层特征 x4(H/32) 上做全局建模
- T2: GlobalToLocalCrossAttn：用 x4 的全局 token 对 x0..x3 做跨尺度跨注意力增强（更偏“skip融合增强”）
两者都可独立开关，便于消融。

实现要点：
- 使用 2D sinusoidal 位置编码（无参数）
- 注意力采用 PyTorch MultiheadAttention（batch_first=True）
- 为了速度与稳定：默认 d_model=256，token 先通过 1x1 conv 降维，再注意力，再映射回原通道

依赖：torch
"""

from __future__ import annotations

from typing import Tuple, Optional, Dict, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """
    返回 (1, h*w, dim) 的 2D sincos 位置编码
    dim 必须是 4 的倍数（我们这里强制）
    """
    if dim % 4 != 0:
        raise ValueError(f"pos_embed dim must be multiple of 4, got {dim}")
    device = device or "cpu"
    grid_y = torch.arange(h, device=device, dtype=torch.float32)
    grid_x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")  # (h,w)

    omega = torch.arange(dim // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (dim // 4)))

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)  # (hw, dim/4)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)

    pos = torch.cat([torch.sin(out_x), torch.cos(out_x), torch.sin(out_y), torch.cos(out_y)], dim=1)  # (hw, dim)
    return pos.unsqueeze(0)  # (1, hw, dim)


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, attn_drop: float = 0.0, drop: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=attn_drop, batch_first=True)
        self.drop_path = nn.Identity()  # 留接口；如需可替换为 stochastic depth
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, L, C)
        x2 = self.norm1(x)
        attn_out, _ = self.attn(x2, x2, x2, need_weights=False)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class BottleneckGlobalTransformer(nn.Module):
    """
    对 x4 做 token attention：
    x4 (N, C4, H4, W4) -> proj to d -> tokens -> transformer -> proj back -> (N, C4, H4, W4)
    """
    def __init__(self, in_channels: int, d_model: int = 256, depth: int = 2, num_heads: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.proj_in = nn.Conv2d(in_channels, d_model, kernel_size=1, bias=False)
        self.proj_out = nn.Conv2d(d_model, in_channels, kernel_size=1, bias=False)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x4.shape
        x = self.proj_in(x4)  # (N, d, h, w)
        x = x.flatten(2).transpose(1, 2)  # (N, hw, d)
        pos = build_2d_sincos_pos_embed(h, w, self.d_model, device=x.device)
        x = x + pos
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(n, self.d_model, h, w)
        x = self.proj_out(x)
        return x4 + x  # residual


class CrossAttentionBlock(nn.Module):
    """
    Q 来自 local tokens，K/V 来自 global tokens
    """
    def __init__(self, dim: int, num_heads: int = 8, attn_drop: float = 0.0, drop: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # q: (N, Lq, C), kv: (N, Lk, C)
        q2 = self.norm_q(q)
        kv2 = self.norm_kv(kv)
        out, _ = self.attn(q2, kv2, kv2, need_weights=False)
        q = q + out
        q = q + self.mlp(self.norm2(q))
        return q


class GlobalToLocalCrossAttn(nn.Module):
    """
    用全局 x4 tokens 去增强各个尺度特征（更贴近“skip融合增强”的效果）。
    - 先把每个尺度投影到 d_model，再做 cross-attn，再投影回原通道并残差相加
    """
    def __init__(self,
                 local_channels: List[int],
                 global_channels: int,
                 d_model: int = 256,
                 depth: int = 1,
                 num_heads: int = 8):
        super().__init__()
        self.d_model = d_model

        self.local_in = nn.ModuleList([nn.Conv2d(ch, d_model, 1, bias=False) for ch in local_channels])
        self.local_out = nn.ModuleList([nn.Conv2d(d_model, ch, 1, bias=False) for ch in local_channels])

        self.global_in = nn.Conv2d(global_channels, d_model, 1, bias=False)

        self.blocks = nn.ModuleList([CrossAttentionBlock(d_model, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, locals_: List[torch.Tensor], x4: torch.Tensor) -> List[torch.Tensor]:
        # x4 -> global tokens
        n, c4, h4, w4 = x4.shape
        g = self.global_in(x4)
        gtok = g.flatten(2).transpose(1, 2)  # (N, Lg, d)
        gpos = build_2d_sincos_pos_embed(h4, w4, self.d_model, device=gtok.device)
        gtok = gtok + gpos

        outs: List[torch.Tensor] = []
        for i, xl in enumerate(locals_):
            n, cl, hl, wl = xl.shape
            q = self.local_in[i](xl).flatten(2).transpose(1, 2)  # (N, Ll, d)
            qpos = build_2d_sincos_pos_embed(hl, wl, self.d_model, device=q.device)
            q = q + qpos

            for blk in self.blocks:
                q = blk(q, gtok)

            q = self.norm(q)
            q = q.transpose(1, 2).reshape(n, self.d_model, hl, wl)
            q = self.local_out[i](q)

            outs.append(xl + q)  # residual enhance

        return outs
