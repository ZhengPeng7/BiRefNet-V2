import torch
import torch.nn as nn
from models.modules.aspp import ASPP
from models.modules.attention import DualBranchDISBlock, BoundaryAwareTransformerBlock
from models.modules.utils import build_norm_layer, build_act_layer
from configs.config import config


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, aspp=False):
        super(BasicDecBlk, self).__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        self.aspp = ASPP(in_channels=inter_channels) if aspp else None
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)
        if self.aspp is not None:
            out = self.aspp(out)
        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


class ResBlk(nn.Module):
    """Pre-activation Residual Block."""

    def __init__(self, in_channels=64, out_channels=None, inter_channels=64, aspp=True):
        super(ResBlk, self).__init__()
        if out_channels is None:
            out_channels = in_channels
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        # norm → act → conv
        self.norm_in = build_norm_layer(in_channels, config.norm)
        self.act_in = build_act_layer(config.act)
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1, bias=False)

        self.aspp = ASPP(in_channels=inter_channels) if aspp else None

        self.norm_out = build_norm_layer(inter_channels, config.norm)
        self.act_out = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1, bias=False)

        if in_channels != out_channels:
            self.conv_resi = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        else:
            self.conv_resi = nn.Identity()

    def forward(self, x):
        residual = self.conv_resi(x)

        out = self.norm_in(x)
        out = self.act_in(out)
        out = self.conv_in(out)

        if self.aspp is not None:
            out = self.aspp(out)

        out = self.norm_out(out)
        out = self.act_out(out)
        out = self.conv_out(out)

        return out + residual


class BasicDecBlkEdgeAware(nn.Module):
    """
    TRUE Edge-Aware Decoder Block
    Improvement: Uses FIXED Sobel operators for real edge detection (non-learnable)
    This ensures actual edge awareness through classical gradient operators
    """
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, aspp=True):
        super(BasicDecBlkEdgeAware, self).__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        # Main semantic path (same as BasicDecBlk)
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        self.aspp = ASPP(in_channels=inter_channels) if aspp else None
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        # FIXED Sobel edge detectors (non-learnable)
        sobel_x = torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
        sobel_y = torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)

        # Register as buffers (non-learnable, saved with model state)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        # Edge processing path
        edge_channels = out_channels // 4
        self.edge_conv1 = nn.Conv2d(in_channels * 2, edge_channels, 1, 1, 0)  # *2 for x and y gradients
        self.edge_norm1 = build_norm_layer(edge_channels, config.norm)
        self.edge_act1 = build_act_layer(config.act)
        self.edge_conv2 = nn.Conv2d(edge_channels, out_channels, 1, 1, 0)

        # Fusion
        self.fusion = nn.Conv2d(out_channels * 2, out_channels, 1, 1, 0)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        # Main semantic path
        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)
        if self.aspp is not None:
            out = self.aspp(out)
        out = self.conv_out(out)
        out = self.norm_out(out)

        # TRUE edge detection using fixed Sobel operators
        # Apply Sobel filters to each channel independently
        edge_x = torch.nn.functional.conv2d(
            x,
            self.sobel_x.repeat(x.size(1), 1, 1, 1),
            padding=1,
            groups=x.size(1)
        )
        edge_y = torch.nn.functional.conv2d(
            x,
            self.sobel_y.repeat(x.size(1), 1, 1, 1),
            padding=1,
            groups=x.size(1)
        )
        edge = torch.cat([edge_x, edge_y], dim=1)  # Concatenate x and y gradients

        # Process edge features
        edge = self.edge_conv1(edge)
        edge = self.edge_norm1(edge)
        edge = self.edge_act1(edge)
        edge = self.edge_conv2(edge)

        # Fuse semantic and edge features
        fused = self.fusion(torch.cat([out, edge], dim=1))

        return fused + identity


class BasicDecBlkDualBranch(nn.Module):
    """
    Dual-Branch DIS Decoder Block.

    Combines boundary-focused and context-focused branches for DIS tasks.
    - Boundary branch: Fine-grained local features for precise edges
    - Context branch: Global attention for semantic understanding

    Best for challenging DIS scenarios with complex object boundaries.
    """
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super(BasicDecBlkDualBranch, self).__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        # Input projection
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        # Dual-branch DIS block
        num_heads = max(1, inter_channels // 16)
        self.dual_branch = DualBranchDISBlock(
            dim=inter_channels,
            num_heads=num_heads,
            mlp_ratio=2.,
        )

        # Output projection
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        # Shortcut
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)

        out = self.dual_branch(out)

        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


class BasicDecBlkDualBranch_MultiScale(nn.Module):
    """
    Multi-scale boundary-aware decoder block.
    Detects boundaries at multiple scales (3x3, 5x5, 7x7) and fuses them.
    """
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super().__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        # Multi-scale boundary branch (3x3, 5x5, 7x7)
        self.boundary_scale1 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels // 4, 3, 1, 1, groups=inter_channels // 4, bias=False),
            build_norm_layer(inter_channels // 4, config.norm),
        )
        self.boundary_scale2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels // 4, 5, 1, 2, groups=inter_channels // 4, bias=False),
            build_norm_layer(inter_channels // 4, config.norm),
        )
        self.boundary_scale3 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels // 4, 7, 1, 3, groups=inter_channels // 4, bias=False),
            build_norm_layer(inter_channels // 4, config.norm),
        )
        # Global pooling branch
        self.boundary_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inter_channels, inter_channels // 4, 1, bias=False),
            build_norm_layer(inter_channels // 4, config.norm),
        )

        self.boundary_fusion = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 1),
            build_norm_layer(inter_channels, config.norm),
            build_act_layer(config.act),
        )

        # Context branch (selected by config.transformer_block)
        num_heads = max(1, inter_channels // 16)
        depth = getattr(config, 'transformer_depth', 1)
        TransformerBlockClass = eval(config.transformer_block)
        self.context_branch = nn.Sequential(*[
            TransformerBlockClass(
                dim=inter_channels,
                num_heads=num_heads,
                mlp_ratio=2.,
            ) for _ in range(depth)
        ])

        # Final fusion
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels, 1),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Conv2d(inter_channels * 2, inter_channels, 1)

        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)

        # Multi-scale boundary
        b1 = self.boundary_scale1(out)
        b2 = self.boundary_scale2(out)
        b3 = self.boundary_scale3(out)
        b_global = self.boundary_global(out)
        b_global = b_global.expand(-1, -1, out.shape[2], out.shape[3])

        boundary_feat = self.boundary_fusion(torch.cat([b1, b2, b3, b_global], dim=1))

        # Context
        context_feat = self.context_branch(out)

        # Fusion
        concat = torch.cat([boundary_feat, context_feat], dim=1)
        gate = self.fusion_gate(concat)
        fused = self.fusion_proj(concat)
        out = gate * boundary_feat + (1 - gate) * context_feat + fused * 0.1

        out = self.conv_out(out)
        out = self.norm_out(out)
        return out + identity


class BasicDecBlkDualBranch_Full(nn.Module):
    """
    Full improvement decoder block combining all enhancements:
    - Explicit edge detection (Sobel)
    - Multi-scale boundary (3x3, 5x5, 7x7)
    - Cross-branch interaction (bidirectional)
    """
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super().__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        # Sobel edge detection
        sobel_x = torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
        sobel_y = torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        self.edge_proj = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels // 2, 1),
            build_norm_layer(inter_channels // 2, config.norm),
            build_act_layer(config.act),
        )

        # Multi-scale boundary
        half_ch = inter_channels // 2
        self.boundary_ms = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(half_ch, half_ch // 4, k, 1, k // 2, groups=half_ch // 4, bias=False),
                build_norm_layer(half_ch // 4, config.norm),
            )
            for k in [3, 5, 7]
        ])
        self.boundary_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(half_ch, half_ch // 4, 1, bias=False),
            build_norm_layer(half_ch // 4, config.norm),
        )
        self.boundary_fusion = nn.Sequential(
            nn.Conv2d(half_ch, inter_channels, 1),
            build_norm_layer(inter_channels, config.norm),
            build_act_layer(config.act),
        )

        # Context branch (selected by config.transformer_block)
        num_heads = max(1, inter_channels // 16)
        depth = getattr(config, 'transformer_depth', 1)
        TransformerBlockClass = eval(config.transformer_block)
        self.context_branch = nn.Sequential(*[
            TransformerBlockClass(
                dim=inter_channels,
                num_heads=num_heads,
                mlp_ratio=2.,
            ) for _ in range(depth)
        ])

        # Cross-branch interaction
        self.b2c = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels // 4, 1),
            build_act_layer(config.act),
            nn.Conv2d(inter_channels // 4, inter_channels, 1),
            nn.Sigmoid(),
        )
        self.c2b = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inter_channels, inter_channels // 4, 1),
            build_act_layer(config.act),
            nn.Conv2d(inter_channels // 4, inter_channels, 1),
            nn.Sigmoid(),
        )

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(inter_channels * 2, inter_channels, 1),
            build_norm_layer(inter_channels, config.norm),
            build_act_layer(config.act),
        )

        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)

        # 1. Sobel edge
        B, C, H, W = out.shape
        sobel_x = self.sobel_x.repeat(C, 1, 1, 1)
        sobel_y = self.sobel_y.repeat(C, 1, 1, 1)
        edge_x = torch.nn.functional.conv2d(out, sobel_x, padding=1, groups=C)
        edge_y = torch.nn.functional.conv2d(out, sobel_y, padding=1, groups=C)
        edge_feat = self.edge_proj(torch.cat([edge_x, edge_y], dim=1))

        # 2. Multi-scale boundary
        ms_feats = [branch(edge_feat) for branch in self.boundary_ms]
        global_feat = self.boundary_global(edge_feat).expand(-1, -1, H, W)
        ms_feats.append(global_feat)
        boundary_feat = self.boundary_fusion(torch.cat(ms_feats, dim=1))

        # 3. Context
        context_feat = self.context_branch(out)

        # 4. Cross-branch interaction
        b2c_weight = self.b2c(boundary_feat)
        context_feat = context_feat * b2c_weight
        c2b_weight = self.c2b(context_feat)
        boundary_feat = boundary_feat * c2b_weight

        # 5. Fusion
        fused = self.fusion(torch.cat([boundary_feat, context_feat], dim=1))

        out = self.conv_out(fused)
        out = self.norm_out(out)
        return out + identity
