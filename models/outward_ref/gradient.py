"""GradientOR: edge-map aux supervision on decoder-stage features + multiplicative (SE)
feature injection (config.out_ref == 'gradient').

Aux target (training-only): an image-derived edge map (default: bilateral-Laplacian, GT-free)
gated by the stage prediction: gdt_label = edge_target * sigmoid(stage_pred).
"""
import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import config
from losses.loss import CompositeLoss
from ..modules.utils import build_norm_layer, build_act_layer
from .base import BaseOR


def _edge_filter(tensor, filter_fn, **kwargs):
    # im_lap-family: edge magnitude of an image-derived tensor, squashed to [0,1).
    return torch.tanh(torch.abs(filter_fn(tensor, **kwargs)))


def _generate_gt_gdt(gts, kernel_size=5):
    """Morphological gradient (dilation - erosion).
    kernel_size is fixed to 5 at all call sites (or_size=1024 default).
    """
    gts = (gts.float() > 0.5).float()
    pad = kernel_size // 2
    dilation = F.max_pool2d(gts, kernel_size=kernel_size, stride=1, padding=pad)
    erosion = -F.max_pool2d(-gts, kernel_size=kernel_size, stride=1, padding=pad)
    return dilation - erosion


def _image_laplacian(x, kernel_size=5):
    """tanh(|Laplacian(grayscale image)|) — dense image edges in [0,1)."""
    grayscale = kornia.color.rgb_to_grayscale(x)
    return _edge_filter(grayscale, kornia.filters.laplacian, kernel_size=kernel_size)


def _bilateral_edge(x, sigma_color):
    """tanh(|Laplacian(bilateral-smoothed gray)|): texture suppressed (edge-preserving), structure kept."""
    grayscale = kornia.color.rgb_to_grayscale(x)
    smooth = kornia.filters.bilateral_blur(grayscale, (5, 5), sigma_color, (1.5, 1.5))
    return _edge_filter(smooth, kornia.filters.laplacian, kernel_size=5)


def _build_supervision_target(supervision_type, x, gts, bilateral_sigma=0.1):
    """OR aux supervision target (or_redesign N_RUNS=3: im_lap_bilateral best design + top1,
    im_lap > gt_mpl). bilateral_sigma = texture-suppression strength (smaller = suppress more)."""
    st = supervision_type
    if st == 'gt_mpl':                                   # v1-style: binary GT morphological gradient
        if gts is None:
            raise ValueError("gt_mpl OR supervision requires gts, got None.")
        return _generate_gt_gdt(gts, kernel_size=5)
    if st == 'im_lap':                                   # raw image Laplacian (> gt_mpl)
        return _image_laplacian(x, kernel_size=5)
    if st == 'im_lap_bilateral':                         # DEFAULT: texture-suppressed Laplacian (GT-free)
        return _bilateral_edge(x, bilateral_sigma)
    raise ValueError(f"Unknown OR supervision_type: {st!r}")


def _build_or_feature_block(name, in_ch, hid, norm, act):
    """OR feature extractor (in_ch→hid). 'sepconv' = depthwise-separable conv (MobileNet/Xception),
    using the project's LN+GELU — the lightweight standard alternative to the 'twobranch' block."""
    if name == 'sepconv':  # depthwise-separable conv: DW 3x3 (per-channel) -> PW 1x1 (mix); LN+GELU
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False), build_norm_layer(in_ch, norm), build_act_layer(act),
            nn.Conv2d(in_ch, hid, 1, 1, 0, bias=False), build_norm_layer(hid, norm), build_act_layer(act))
    raise ValueError(f"Unknown OR feature_block: {name!r}")


class _GradientStage(nn.Module):
    """Per-stage submodule used inside GradientOR.

    - feature extractor -> features_for_pred (sepconv, or the twobranch trunk+edge+fusion)
    - gdt_convs_pred: 1-channel aux head (trained with gdt_label)
    - gdt_convs_attn (optional): per-channel attention for SE feature injection
    """
    def __init__(self, in_channels, hidden_channels, norm, act, inject, feature_block='sepconv'):
        super().__init__()
        # Feature extractor producing features_for_pred (hid ch). 'sepconv' (default) = depthwise-
        # separable conv (standard, lightweight); 'twobranch' = legacy parallel trunk + branch + fusion.
        self.feature_block = feature_block
        if feature_block == 'twobranch':
            self._build_twobranch(in_channels, hidden_channels, norm, act)
        else:  # 'sepconv'
            self.feat = _build_or_feature_block(feature_block, in_channels, hidden_channels, norm, act)
        self.gdt_convs_pred = nn.Sequential(nn.Conv2d(hidden_channels, 1, 1, 1, 0))
        self.inject = inject
        if inject:
            self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def _build_twobranch(self, in_channels, hidden_channels, norm, act):
        # twobranch (original design, self-contained): plain-conv trunk + parallel conv->dwconv edge
        # branch -> 1x1 fusion. Always built with both branches (the boundary branch is intrinsic here).
        self.gdt_convs = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels, norm),
            build_act_layer(act),
        )
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels // 2, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels // 2, norm),
            build_act_layer(act),
            nn.Conv2d(hidden_channels // 2, hidden_channels // 2, 3, 1, 1, groups=hidden_channels // 2),
            build_norm_layer(hidden_channels // 2, norm),
        )
        self.fusion = nn.Conv2d(hidden_channels + hidden_channels // 2, hidden_channels, 1)

    def forward(self, features, supervision_map, out_ref, training):
        if self.feature_block == 'twobranch':
            gdt_features = self.gdt_convs(features)
            boundary_features = self.boundary_conv(features)
            features_for_pred = self.fusion(torch.cat([gdt_features, boundary_features], dim=1))
        else:  # 'sepconv'
            features_for_pred = self.feat(features)

        gdt_pred = None
        gdt_label = None
        if training and out_ref is not None and supervision_map is not None:
            gdt_pred = self.gdt_convs_pred(features_for_pred).sigmoid()
            gdt_label = out_ref * F.interpolate(
                supervision_map, size=out_ref.shape[2:], mode='bilinear', align_corners=True
            ).sigmoid()

        if self.inject:
            attn = self.gdt_convs_attn(features_for_pred)
            refined_features = features * (1 + attn.sigmoid())   # multiplicative (SE) gate
        else:
            refined_features = features

        return refined_features, gdt_pred, gdt_label


class GradientOR(BaseOR):
    """Edge / morphological-gradient aux supervision + multiplicative feature injection.

    Config (configs/model.py):
        config.or_gradient = {
            'feature_block': 'sepconv',  # 'sepconv' (default) | 'twobranch' (self-contained)
            'inject': True,
            'hidden_channels': 16,
            'loss': {'bce': 1.0}  # or any composite registered in loss_name_to_class
        }
    """

    def __init__(self, stage_channels):
        super().__init__()
        cfg = config.or_gradient
        self.supervision_type = cfg.get('supervision_type', 'im_lap_bilateral')
        self.bilateral_sigma = cfg.get('bilateral_sigma', 0.1)  # texture-suppression strength (bilateral targets)
        self.stages = nn.ModuleList([
            _GradientStage(
                in_channels=c,
                hidden_channels=cfg['hidden_channels'],
                norm=config.norm,
                act=config.act,
                inject=cfg['inject'],
                feature_block=cfg.get('feature_block', 'sepconv'), # 'sepconv' (default) | 'twobranch'
            )
            for c in stage_channels
        ])
        self.criterion = CompositeLoss(cfg['loss'])

    def prepare(self, x, gts, training):
        if not training:
            return None
        return {'out_ref': _build_supervision_target(self.supervision_type, x, gts, self.bilateral_sigma)}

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
