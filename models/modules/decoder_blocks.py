import torch
import torch.nn as nn
from models.modules.aspp import ASPP
from models.modules.utils import build_norm_layer, build_act_layer
from configs.config import config


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super(BasicDecBlk, self).__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        if config.dec_att == 'ASPP':
            self.dec_att = ASPP(in_channels=inter_channels)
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
        if hasattr(self, 'dec_att'):
            out = self.dec_att(out)
        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


class ResBlk(nn.Module):
    """Pre-activation Residual Block."""

    def __init__(self, in_channels=64, out_channels=None, inter_channels=64):
        super(ResBlk, self).__init__()
        if out_channels is None:
            out_channels = in_channels
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        # norm → act → conv
        self.norm_in = build_norm_layer(in_channels, config.norm)
        self.act_in = build_act_layer(config.act)
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1, bias=False)

        if config.dec_att == 'ASPP':
            self.dec_att = ASPP(in_channels=inter_channels)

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

        if hasattr(self, 'dec_att') and not isinstance(self.dec_att, type(None)):
            out = self.dec_att(out)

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
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super(BasicDecBlkEdgeAware, self).__init__()
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        # Main semantic path (same as BasicDecBlk)
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        if config.dec_att == 'ASPP':
            self.dec_att = ASPP(in_channels=inter_channels)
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
        if hasattr(self, 'dec_att'):
            out = self.dec_att(out)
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
