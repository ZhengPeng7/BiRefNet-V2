import torch
import torch.nn as nn
from models.modules.aspp import ASPP
from models.modules.utils import build_norm_layer, build_act_layer
from config import Config


config = Config()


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

    def forward(self, x):
        x = self.conv_in(x)
        x = self.norm_in(x)
        x = self.act_in(x)
        if hasattr(self, 'dec_att'):
            x = self.dec_att(x)
        x = self.conv_out(x)
        x = self.norm_out(x)
        return x


class ResBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=None, inter_channels=64):
        super(ResBlk, self).__init__()
        if out_channels is None:
            out_channels = in_channels
        inter_channels = in_channels // 4 if config.dec_channels_inter == 'adap' else 64

        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        if config.dec_att == 'ASPP':
            self.dec_att = ASPP(in_channels=inter_channels)

        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)
        
        self.conv_resi = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        _x = self.conv_resi(x)
        x = self.conv_in(x)
        x = self.norm_in(x)
        x = self.act_in(x)
        if hasattr(self, 'dec_att'):
            x = self.dec_att(x)
        x = self.conv_out(x)
        x = self.norm_out(x)
        return x + _x
