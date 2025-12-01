import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import build_norm_layer, build_act_layer
from configs.config import config


class SemanticallyGuidedGate(nn.Module):
    def __init__(self, semantic_channels, high_freq_channels):
        super(SemanticallyGuidedGate, self).__init__()

        self.conv_in = nn.Conv2d(semantic_channels, high_freq_channels, kernel_size=3, padding=1, bias=False)
        self.norm_in = build_norm_layer(high_freq_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        self.conv_out = nn.Conv2d(high_freq_channels, high_freq_channels, kernel_size=1, padding=0, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)

    def forward(self, x_semantic, x_high_freq):
        """
        Args:
            x_semantic: semantic features from Backbone (DINO)
            x_high_freq: high-freq features from Inward Reference
        """
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        g = self.conv_in(x_semantic)
        g = self.norm_in(g)
        g = self.act_in(g)

        g = self.conv_out(g)
        gate = torch.sigmoid(g)

        return x_high_freq * gate


class SimpleConvs(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        inter_channels: int = 64,
        use_norm: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()

        if inter_channels is None:
            inter_channels = min(in_channels, 64)

        layers = []

        layers.append(nn.Conv2d(in_channels, inter_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(inter_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        layers.append(nn.Conv2d(inter_channels, out_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(out_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)
