import torch.nn as nn
from models.modules.aspp import ASPP
from models.modules.attention import DualBranchDISBlock
from models.modules.utils import build_norm_layer, build_act_layer
from configs.config import config


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, aspp=False):
        super().__init__()
        inter_channels = config.dec_channels_inter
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
    def __init__(self, in_channels=64, out_channels=None, inter_channels=64, aspp=True):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        inter_channels = config.dec_channels_inter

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



class BasicDecBlkDualBranch(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64):
        super().__init__()
        inter_channels = config.dec_channels_inter

        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        num_heads = max(1, inter_channels // 16)
        self.dual_branch = DualBranchDISBlock(
            dim=inter_channels,
            num_heads=num_heads,
            mlp_ratio=2.,
        )

        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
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

        out = self.dual_branch(out)

        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


# Name → class registry (config.dec_blk and the squeeze_block prefix select by string).
DEC_BLK_REGISTRY = {
    'BasicDecBlk': BasicDecBlk,
    'ResBlk': ResBlk,
    'BasicDecBlkDualBranch': BasicDecBlkDualBranch,
}
