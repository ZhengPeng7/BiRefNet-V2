"""GradientOR: edge / morphological-gradient aux supervision on decoder features,
plus optional multiplicative feature injection (config.out_ref == 'gradient').

Note: the supervision target is NOT bit-for-bit identical to the reference BiRefNet —
the label is gt * sigmoid(m) (sigmoid inside the product), and im_lap/im_sob/gt_lap/gt_sob
wrap the edge filter in tanh(abs(.)). These are intentional design choices of this variant.
"""
import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import config
from losses.loss import CompositeLoss
from ..modules.utils import build_norm_layer, build_act_layer
from .base import BaseOR


_SUPERVISION_TYPES = ('im_lap', 'im_sob', 'gt_mpl', 'gt_lap', 'gt_sob')
_GT_TYPES = {'gt_mpl', 'gt_lap', 'gt_sob'}


def _generate_gt_gdt(gts, kernel_size=5):
    """Morphological gradient (dilation - erosion).
    kernel_size is fixed to 5 at all call sites (or_size=1024 default).
    """
    gts = (gts.float() > 0.5).float()
    pad = kernel_size // 2
    dilation = F.max_pool2d(gts, kernel_size=kernel_size, stride=1, padding=pad)
    erosion = -F.max_pool2d(-gts, kernel_size=kernel_size, stride=1, padding=pad)
    return dilation - erosion


def _edge_filter(tensor, filter_fn, **kwargs):
    return torch.tanh(torch.abs(filter_fn(tensor, **kwargs)))


class _GradientStage(nn.Module):
    """Per-stage submodule used inside GradientOR.

    - gdt_convs: 3x3 conv trunk producing hidden features
    - boundary_conv (optional): parallel dw branch fused by 1x1
    - gdt_convs_pred: 1-channel aux head (trained with gdt_label)
    - gdt_convs_attn (optional): per-channel attention for feature injection
    """
    def __init__(self, in_channels, hidden_channels, norm, act, boundary_aware, inject):
        super().__init__()
        self.gdt_convs = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels, norm),
            build_act_layer(act),
        )
        self.boundary_aware = boundary_aware
        if boundary_aware:
            self.boundary_conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // 2, 3, 1, 1, bias=False),
                build_norm_layer(hidden_channels // 2, norm),
                build_act_layer(act),
                nn.Conv2d(hidden_channels // 2, hidden_channels // 2, 3, 1, 1, groups=hidden_channels // 2),
                build_norm_layer(hidden_channels // 2, norm),
            )
            self.fusion = nn.Conv2d(hidden_channels + hidden_channels // 2, hidden_channels, 1)
        self.gdt_convs_pred = nn.Sequential(nn.Conv2d(hidden_channels, 1, 1, 1, 0))
        self.inject = inject
        if inject:
            self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def forward(self, features, supervision_map, out_ref, training):
        gdt_features = self.gdt_convs(features)
        if self.boundary_aware:
            boundary_features = self.boundary_conv(features)
            features_for_pred = self.fusion(torch.cat([gdt_features, boundary_features], dim=1))
        else:
            features_for_pred = gdt_features

        gdt_pred = None
        gdt_label = None
        if training and supervision_map is not None and out_ref is not None:
            gdt_pred = self.gdt_convs_pred(features_for_pred).sigmoid()
            gdt_label = out_ref * F.interpolate(
                supervision_map, size=out_ref.shape[2:], mode='bilinear', align_corners=True
            ).sigmoid()

        if self.inject:
            gdt_attn = self.gdt_convs_attn(features_for_pred).sigmoid()
            refined_features = features * (1 + gdt_attn)
        else:
            refined_features = features

        return refined_features, gdt_pred, gdt_label


class GradientOR(BaseOR):
    """Original OR: edge/gradient aux supervision + optional multiplicative feature injection.

    Config (configs/model.py):
        config.or_gradient = {
            'supervision_type': 'gt_mpl' | 'gt_lap' | 'gt_sob' | 'im_lap' | 'im_sob',
            'boundary_aware': True,
            'inject': True,
            'hidden_channels': 16,
            'loss': {'bce': 1.0}  # or any composite registered in loss_name_to_class
        }
    """

    def __init__(self, stage_channels):
        super().__init__()
        cfg = config.or_gradient

        self.supervision_type = cfg['supervision_type']
        if self.supervision_type not in _SUPERVISION_TYPES:
            raise ValueError(
                f"or_gradient.supervision_type={self.supervision_type!r} is unknown. "
                f"Choose from {_SUPERVISION_TYPES}."
            )
        self.supervision_needs_gts = self.supervision_type in _GT_TYPES

        self.stages = nn.ModuleList([
            _GradientStage(
                in_channels=c,
                hidden_channels=cfg['hidden_channels'],
                norm=config.norm,
                act=config.act,
                boundary_aware=cfg['boundary_aware'],
                inject=cfg['inject'],
            )
            for c in stage_channels
        ])
        self.criterion = CompositeLoss(cfg['loss'])

    def prepare(self, x, gts, training):
        if not training:
            return None
        t = self.supervision_type
        if self.supervision_needs_gts and gts is None:
            raise ValueError(f"supervision_type={t!r} requires gts, got None.")

        if t == 'im_lap':
            grayscale = kornia.color.rgb_to_grayscale(x)
            out_ref = _edge_filter(grayscale, kornia.filters.laplacian, kernel_size=5)
        elif t == 'im_sob':
            grayscale = kornia.color.rgb_to_grayscale(x)
            out_ref = _edge_filter(grayscale, kornia.filters.sobel)
        elif t == 'gt_mpl':
            out_ref = _generate_gt_gdt(gts, kernel_size=5)
        elif t == 'gt_lap':
            out_ref = _edge_filter(gts, kornia.filters.laplacian, kernel_size=5)
        elif t == 'gt_sob':
            out_ref = _edge_filter(gts, kornia.filters.sobel)
        return {'out_ref': out_ref}

    def forward_stage(self, stage_idx, feat, ms_out, ctx, training):
        out_ref = ctx['out_ref'] if ctx is not None else None
        refined, pred, label = self.stages[stage_idx](feat, ms_out, out_ref, training)
        aux = None
        if training and pred is not None:
            aux = {'origin': 'stage', 'pred': pred, 'label': label}
        return refined, aux

    def compute_loss(self, collected_auxes):
        total = 0.
        sub = {}
        for aux in collected_auxes:
            p, gt = aux['pred'], aux['label']
            if p.shape[-2:] != gt.shape[-2:]:
                p = F.interpolate(p, size=gt.shape[2:], mode='bilinear', align_corners=True)
            _loss, _dict = self.criterion(p, gt)
            total = total + _loss
            for k, v in _dict.items():
                sub[k] = sub.get(k, 0.) + v
        return total, sub
