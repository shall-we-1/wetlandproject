"""
UNet++ Decoder (Nested Skip Connections) - PyTorch
==================================================

适配 ResNet 编码器多尺度特征（x0..x4），用于语义分割。
- 默认假设特征分辨率：
  x0: H/2, x1: H/4, x2: H/8, x3: H/16, x4: H/32
- 先用 1x1 conv 将编码器通道投影到 base_channels * 2^i，减小显存
- 支持 deep supervision：输出 X_0,1 .. X_0,4 的多分支 logits（上采样到输入尺寸）

输入：
  feats: dict with keys {"x0","x1","x2","x3","x4"}
  out_size: (H, W)  # 输入图像原始尺寸，用于最终上采样

输出：
  if deep_supervision=False:
      logits: Tensor (N, num_classes, H, W)
  else:
      logits_list: List[Tensor] length=4, each (N, num_classes, H, W)

"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch, 3, 1),
            ConvBNReLU(out_ch, out_ch, 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureProjector(nn.Module):
    """
    用 1x1 conv 将编码器输出通道对齐到 decoder 通道（base*2^i）
    """
    def __init__(self, in_chs: List[int], base_channels: int):
        super().__init__()
        assert len(in_chs) == 5, "expect 5 scales for x0..x4"
        out_chs = [base_channels * (2 ** i) for i in range(5)]
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_chs[i], out_chs[i], kernel_size=1, bias=False),
                nn.BatchNorm2d(out_chs[i]),
                nn.ReLU(inplace=True),
            )
            for i in range(5)
        ])
        self.out_chs = out_chs

    def forward(self, feats: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        xs = [feats["x0"], feats["x1"], feats["x2"], feats["x3"], feats["x4"]]
        ys = [self.proj[i](xs[i]) for i in range(5)]
        return ys  # y0..y4


class UNetPlusPlusDecoder(nn.Module):
    def __init__(self,
                 encoder_channels: List[int],
                 num_classes: int = 6,
                 base_channels: int = 32,
                 deep_supervision: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.deep_supervision = deep_supervision

        # 1) project encoder channels -> decoder channels
        self.projector = FeatureProjector(encoder_channels, base_channels=base_channels)
        ch = self.projector.out_chs  # [C,2C,4C,8C,16C]

        # 2) build nested conv blocks: conv_{i}_{j}
        # node X_{i,j}: out channels = ch[i]
        # in channels = j*ch[i] + ch[i+1] (upsampled)
        self.blocks = nn.ModuleDict()
        for j in range(1, 5):  # columns 1..4
            for i in range(0, 5 - j):  # rows
                in_ch = j * ch[i] + ch[i + 1]
                out_ch = ch[i]
                self.blocks[f"conv_{i}_{j}"] = DoubleConv(in_ch, out_ch)

        # 3) segmentation heads (deep supervision)
        if deep_supervision:
            self.heads = nn.ModuleList([
                nn.Conv2d(ch[0], num_classes, kernel_size=1) for _ in range(4)  # for X_0,1..X_0,4
            ])
        else:
            self.head = nn.Conv2d(ch[0], num_classes, kernel_size=1)

    def forward(self,
                feats: Dict[str, torch.Tensor],
                out_size: Tuple[int, int]) -> Union[torch.Tensor, List[torch.Tensor]]:
        # y0..y4
        y = self.projector(feats)
        # nodes[i][j]
        nodes: List[List[torch.Tensor]] = [[None for _ in range(5)] for _ in range(5)]
        for i in range(5):
            nodes[i][0] = y[i]

        # build columns
        for j in range(1, 5):
            for i in range(0, 5 - j):
                target_hw = nodes[i][0].shape[-2:]
                up = F.interpolate(nodes[i + 1][j - 1], size=target_hw, mode="bilinear", align_corners=False)
                cat = torch.cat([nodes[i][k] for k in range(j)] + [up], dim=1)
                nodes[i][j] = self.blocks[f"conv_{i}_{j}"](cat)

        if self.deep_supervision:
            outs: List[torch.Tensor] = []
            # X_0,1..X_0,4
            for idx, j in enumerate(range(1, 5)):
                logit = self.heads[idx](nodes[0][j])
                logit = F.interpolate(logit, size=out_size, mode="bilinear", align_corners=False)
                outs.append(logit)
            return outs
        else:
            logit = self.head(nodes[0][4])
            logit = F.interpolate(logit, size=out_size, mode="bilinear", align_corners=False)
            return logit
