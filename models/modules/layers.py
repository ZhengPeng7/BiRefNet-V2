import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import build_norm_layer, build_act_layer
from configs.config import config


class SemanticallyGuidedGate0(nn.Module):
    def __init__(self, semantic_channels, high_freq_channels):
        super().__init__()

        self.conv_in = nn.Conv2d(semantic_channels, high_freq_channels, kernel_size=3, padding=1, bias=False)
        self.norm_in = build_norm_layer(high_freq_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        self.conv_out = nn.Conv2d(high_freq_channels, high_freq_channels, kernel_size=1, padding=0, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        g = self.conv_in(x_semantic)
        g = self.norm_in(g)
        g = self.act_in(g)

        g = self.conv_out(g)
        gate = torch.sigmoid(g)

        return x_high_freq * gate


class SemanticallyGuidedGate1(nn.Module):
    def __init__(self, semantic_channels, high_freq_channels):
        super().__init__()

        mid_channels = max(16, high_freq_channels // 4)

        self.conv_sem_align = nn.Conv2d(semantic_channels, mid_channels, 1, bias=False)
        self.conv_det_align = nn.Conv2d(high_freq_channels, mid_channels, 1, bias=False)

        self.branch_1x1 = nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels * 2, 3, padding=1, groups=mid_channels * 2, bias=False),
            nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        )

        self.norm = build_norm_layer(mid_channels, config.norm)
        self.act = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(mid_channels, high_freq_channels, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)
        nn.init.kaiming_normal_(self.conv_sem_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv_det_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_1x1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[0].weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[1].weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        feat_sem = self.conv_sem_align(x_semantic)
        feat_det = self.conv_det_align(x_high_freq)
        x_fused = torch.cat([feat_sem, feat_det], dim=1)

        g = self.branch_1x1(x_fused) + self.branch_3x3(x_fused)
        g = self.norm(g)
        g = self.act(g)
        gate = torch.sigmoid(self.conv_out(g))

        return x_high_freq * gate


class SemanticallyGuidedGate2(nn.Module):
    def __init__(self, semantic_channels, high_freq_channels):
        super().__init__()

        mid_ch = max(16, high_freq_channels // 4)

        self.sem_align = nn.Conv2d(semantic_channels, mid_ch, 1, bias=False)
        self.hf_align = nn.Conv2d(high_freq_channels, mid_ch, 1, bias=False)

        self.ms_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(mid_ch * 2, mid_ch, k, padding=k // 2, groups=mid_ch, bias=False),
                nn.Conv2d(mid_ch, mid_ch, 1, bias=False)
            ) for k in [1, 3, 5]
        ])
        self.ms_fuse = nn.Conv2d(mid_ch * 3, mid_ch, 1, bias=False)

        self.edge_conv = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False),
            nn.Conv2d(mid_ch, mid_ch, 1, bias=False)
        )

        self.norm = build_norm_layer(mid_ch, config.norm)
        self.act = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(mid_ch, high_freq_channels, 1, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m is not self.conv_out:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        f_sem = self.sem_align(x_semantic)
        f_hf = self.hf_align(x_high_freq)
        f_cat = torch.cat([f_sem, f_hf], dim=1)

        ms_feats = [conv(f_cat) for conv in self.ms_convs]
        f_ms = self.ms_fuse(torch.cat(ms_feats, dim=1))

        f_edge = self.edge_conv(f_hf)
        g = f_ms + f_edge

        g = self.norm(g)
        g = self.act(g)
        gate = torch.sigmoid(self.conv_out(g))

        return x_high_freq * gate


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, use_norm=True, use_act=True):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=not use_norm)
        self.norm = build_norm_layer(embed_dim, config.norm) if use_norm else nn.Identity()
        self.act = build_act_layer(config.act) if use_act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class SimpleConvs(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        inter_channels: int = 64,
        compress_dim: int = None,
        use_norm: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()

        if inter_channels is None:
            inter_channels = min(in_channels, 64)

        if compress_dim and in_channels > compress_dim:
            self.compress = PatchEmbedding(in_channels, compress_dim, use_norm, use_act)
            in_channels = compress_dim
        else:
            self.compress = None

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
        if self.compress is not None:
            x = self.compress(x)
        return self.blocks(x)


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, ks=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ks, s, p)

    def forward(self, x):
        return self.conv(x)
