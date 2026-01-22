import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import build_norm_layer, build_act_layer
from configs.config import config


class SemanticallyGuidedGate0(nn.Module):
    """
    A simple implementation of Semantically Guided Gate.
    This version uses a straightforward approach with a single 3x3 conv followed by a 1x1 conv
    to generate the gating weights from semantic features.
    No computation on the high-frequency features is performed before gating.
    """
    def __init__(self, semantic_channels, high_freq_channels):
        super(SemanticallyGuidedGate0, self).__init__()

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


class SemanticallyGuidedGate1(nn.Module):
    def __init__(self, semantic_channels, high_freq_channels):
        """
        SGG v1: Full-Resolution, Aggressive Channel Squeeze Gating.
        Maintains full spatial resolution for precise detailing, while aggressively
        compressing channel dimensions to minimize computational overhead.
        """
        super(SemanticallyGuidedGate1, self).__init__()

        # [CORE OPTIMIZATION] Aggressive Bottleneck
        # Compress channels to 1/4 of input, with a hard floor of 16.
        # E.g., Input 128 -> Mid 32. This makes 3x3 convs ~16x faster.
        mid_channels = max(16, high_freq_channels // 4)

        # 1. Input Compression (Squeeze layers)
        self.conv_sem_align = nn.Conv2d(semantic_channels, mid_channels, 1, bias=False)
        self.conv_det_align = nn.Conv2d(high_freq_channels, mid_channels, 1, bias=False)

        # 2. Dual-Path Processing (Running on low channels at full res)
        # Path A: 1x1 Pixel Alignment
        self.branch_1x1 = nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)

        # Path B: 3x3 Depthwise Separable (Context)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels * 2, 3, padding=1, groups=mid_channels * 2, bias=False),
            nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        )

        # 3. Post-process Block
        self.norm = build_norm_layer(mid_channels, config.norm)
        self.act = build_act_layer(config.act)

        # 4. Gate Reconstruction (Expand back to original channels)
        self.conv_out = nn.Conv2d(mid_channels, high_freq_channels, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self):
        # Initialize bias to 2.0 to start with an open gate (Identity mapping approx.)
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)

        # Standard initialization for other layers
        nn.init.kaiming_normal_(self.conv_sem_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv_det_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_1x1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[0].weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[1].weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x_semantic, x_high_freq):
        """
        Args:
            x_semantic: Low-res semantic features.
            x_high_freq: High-res detail features (kept at full resolution).
        """
        # 1. Upsample Semantics to match High-Freq resolution (e.g., to 1024x1024)
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        # 2. Extract & Aggressively Compress
        # Input C=128 -> Compressed C=32 (Full HxW)
        feat_sem = self.conv_sem_align(x_semantic)
        feat_det = self.conv_det_align(x_high_freq)

        # 3. Dense Fusion
        # C=64 (Full HxW)
        x_fused = torch.cat([feat_sem, feat_det], dim=1)

        # 4. Dual-Path Processing (Very fast due to low channels)
        g = self.branch_1x1(x_fused) + self.branch_3x3(x_fused)
        g = self.norm(g)
        g = self.act(g)

        # 5. Generate Gate (Expand C=32 -> C=128)
        gate = torch.sigmoid(self.conv_out(g))

        # 6. Modulate (Apply pixel-perfect gate to original details)
        return x_high_freq * gate


class SemanticallyGuidedGate2(nn.Module):
    """
    SGG v2: Multi-scale + Boundary-aware Gating.
    Improves upon v1 by adding multi-scale context and explicit boundary enhancement.
    """
    def __init__(self, semantic_channels, high_freq_channels):
        super(SemanticallyGuidedGate2, self).__init__()

        mid_ch = max(16, high_freq_channels // 4)

        # 1. Feature alignment (squeeze)
        self.sem_align = nn.Conv2d(semantic_channels, mid_ch, 1, bias=False)
        self.hf_align = nn.Conv2d(high_freq_channels, mid_ch, 1, bias=False)

        # 2. Multi-scale fusion (capture boundaries at different scales)
        self.ms_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(mid_ch * 2, mid_ch, k, padding=k // 2, groups=mid_ch, bias=False),
                nn.Conv2d(mid_ch, mid_ch, 1, bias=False)
            ) for k in [1, 3, 5]
        ])
        self.ms_fuse = nn.Conv2d(mid_ch * 3, mid_ch, 1, bias=False)

        # 3. Boundary enhancement branch
        self.edge_conv = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False),
            nn.Conv2d(mid_ch, mid_ch, 1, bias=False)
        )

        # 4. Output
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

        # Align features
        f_sem = self.sem_align(x_semantic)
        f_hf = self.hf_align(x_high_freq)
        f_cat = torch.cat([f_sem, f_hf], dim=1)

        # Multi-scale processing
        ms_feats = [conv(f_cat) for conv in self.ms_convs]
        f_ms = self.ms_fuse(torch.cat(ms_feats, dim=1))

        # Boundary enhancement
        f_edge = self.edge_conv(f_hf)
        g = f_ms + f_edge

        g = self.norm(g)
        g = self.act(g)
        gate = torch.sigmoid(self.conv_out(g))

        return x_high_freq * gate


class PatchEmbedding(nn.Module):
    """Linear projection (1x1 conv) for compressing high-dim space-to-depth output."""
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

        # Optional compression for high-dim inputs (e.g., overlapped space-to-depth)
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
        super(BasicLatBlk, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ks, s, p)

    def forward(self, x):
        x = self.conv(x)
        return x
