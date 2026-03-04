"""
ResNet50 Encoder (supports 6-channel input) for Segmentation
===========================================================

- Uses torchvision ResNet50 backbone
- Adapts first conv layer to arbitrary in_channels (default 6)
- Returns multi-scale feature maps for UNet/UNet++ style decoders

Feature maps (for input HxW):
  x0: after stem (conv1+bn+relu)         -> H/2
  x1: after maxpool + layer1            -> H/4
  x2: after layer2                      -> H/8
  x3: after layer3                      -> H/16
  x4: after layer4                      -> H/32

Channels (ResNet50):
  x0: 64, x1: 256, x2: 512, x3: 1024, x4: 2048

依赖:
  pip install torchvision
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

try:
    from torchvision.models import resnet50
    try:
        from torchvision.models import ResNet50_Weights
    except Exception:
        ResNet50_Weights = None
except Exception as e:
    raise ImportError("需要 torchvision 才能使用 ResNet50 encoder：pip install torchvision") from e


def adapt_first_conv(conv: nn.Conv2d, in_channels: int, pretrained: bool) -> nn.Conv2d:
    """
    将 torchvision resnet 的 conv1 从 3 通道适配到 in_channels（例如 6）。
    - pretrained=True: 复制/均值扩展预训练权重
    - pretrained=False: Kaiming 初始化
    """
    if conv.in_channels == in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=(conv.bias is not None),
    )

    with torch.no_grad():
        if pretrained:
            w = conv.weight  # (out,3,kh,kw)
            if w.shape[1] != 3:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            else:
                if in_channels > 3:
                    new_w = torch.zeros((w.shape[0], in_channels, w.shape[2], w.shape[3]), dtype=w.dtype)
                    new_w[:, :3, :, :] = w
                    mean_w = w.mean(dim=1, keepdim=True)  # (out,1,kh,kw)
                    new_w[:, 3:, :, :] = mean_w.repeat(1, in_channels - 3, 1, 1)
                    new_conv.weight.copy_(new_w)
                else:
                    new_conv.weight.copy_(w[:, :in_channels, :, :])
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")

        if new_conv.bias is not None:
            nn.init.zeros_(new_conv.bias)

    return new_conv


class ResNet50Encoder(nn.Module):
    def __init__(self, in_channels: int = 6, pretrained: bool = True):
        super().__init__()

        if pretrained and ResNet50_Weights is not None:
            backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        else:
            backbone = resnet50(weights=None)

        backbone.conv1 = adapt_first_conv(backbone.conv1, in_channels=in_channels, pretrained=pretrained)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.out_channels = [64, 256, 512, 1024, 2048]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x0 = self.relu(x)               # H/2

        x = self.maxpool(x0)            # H/4
        x1 = self.layer1(x)             # H/4
        x2 = self.layer2(x1)            # H/8
        x3 = self.layer3(x2)            # H/16
        x4 = self.layer4(x3)            # H/32

        return {"x0": x0, "x1": x1, "x2": x2, "x3": x3, "x4": x4}


if __name__ == "__main__":
    m = ResNet50Encoder(in_channels=6, pretrained=False)
    inp = torch.randn(2, 6, 256, 256)
    feats = m(inp)
    for k, v in feats.items():
        print(k, tuple(v.shape))
