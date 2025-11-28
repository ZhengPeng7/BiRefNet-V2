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
