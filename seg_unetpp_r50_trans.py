"""
Segmentation Model: ResNet50(6ch) + UNet++ + Transformer plugins
===============================================================

可开关模块：
- T1: bottleneck transformer on x4
- T2: global-to-local cross attention: enhance x0..x3 using x4 global context

注意：两者都设计成“可消融”：on/off 即可。

依赖：
- resnet50_encoder_6ch.py
- unetpp_decoder.py
- transformer_modules.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Union, Dict

import torch
import torch.nn as nn

from resnet50_encoder_6ch import ResNet50Encoder
from unetpp_decoder import UNetPlusPlusDecoder
from transformer_modules import BottleneckGlobalTransformer, GlobalToLocalCrossAttn


@dataclass
class TransformerConfig:
    use_bottleneck: bool = True
    use_global2local: bool = True
    d_model: int = 256
    depth_bottleneck: int = 2
    depth_global2local: int = 1
    num_heads: int = 8


class ResNet50UNetPP_Trans(nn.Module):
    def __init__(self,
                 in_channels: int = 6,
                 num_classes: int = 6,
                 base_channels: int = 32,
                 encoder_pretrained: bool = True,
                 deep_supervision: bool = False,
                 tcfg: TransformerConfig = TransformerConfig()):
        super().__init__()
        self.encoder = ResNet50Encoder(in_channels=in_channels, pretrained=encoder_pretrained)

        # Transformer plugins
        self.tcfg = tcfg
        if tcfg.use_bottleneck:
            self.bottleneck_t = BottleneckGlobalTransformer(
                in_channels=self.encoder.out_channels[-1],
                d_model=tcfg.d_model,
                depth=tcfg.depth_bottleneck,
                num_heads=tcfg.num_heads
            )
        else:
            self.bottleneck_t = None

        if tcfg.use_global2local:
            # enhance x0..x3 (exclude x4)
            self.g2l = GlobalToLocalCrossAttn(
                local_channels=self.encoder.out_channels[:-1],
                global_channels=self.encoder.out_channels[-1],
                d_model=tcfg.d_model,
                depth=tcfg.depth_global2local,
                num_heads=tcfg.num_heads
            )
        else:
            self.g2l = None

        self.decoder = UNetPlusPlusDecoder(
            encoder_channels=self.encoder.out_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            deep_supervision=deep_supervision
        )
        self.deep_supervision = deep_supervision

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        h, w = x.shape[-2], x.shape[-1]
        feats = self.encoder(x)  # x0..x4

        # T1
        if self.bottleneck_t is not None:
            feats["x4"] = self.bottleneck_t(feats["x4"])

        # T2 (x0..x3 enhanced by x4)
        if self.g2l is not None:
            locals_ = [feats["x0"], feats["x1"], feats["x2"], feats["x3"]]
            enh = self.g2l(locals_, feats["x4"])
            feats["x0"], feats["x1"], feats["x2"], feats["x3"] = enh

        out = self.decoder(feats, out_size=(h, w))
        return out
