"""EncirclementOR: directional outward-ray enclosure field (config.out_ref == 'encircle').

Default OR strategy (round-2 winner). For each pixel, in 8 outward directions, the cumulative-max
of the soft mask measures whether foreground is hit going outward; the mean over directions is a
per-pixel ENCLOSURE field. enc high + mask low = a background gap enclosed by FG (a hole, DIS
failure #1); mask high + enc low = an unsupported foreground tip (thin protrusion to protect).
A LOCAL ray-cast estimate that survives where flood-fill's global background mass collapses;
computable from the prediction alone at inference. The enclosure field is both injected into the
decoder features / final pred AND deep-supervised against the GT enclosure field.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import config
from losses.loss import CompositeLoss
from ..modules.utils import build_norm_layer, build_act_layer
from .base import BaseOR


_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _shift(x, dy, dx):
    """y[...,i,j] = x[...,i-dy,j-dx], zero-filled outside (no wrap)."""
    H, W = x.shape[-2:]
    y = torch.zeros_like(x)
    si0, si1 = max(0, -dy), min(H, H - dy)
    di0, di1 = max(0, dy), min(H, H + dy)
    sj0, sj1 = max(0, -dx), min(W, W - dx)
    dj0, dj1 = max(0, dx), min(W, W + dx)
    y[..., di0:di1, dj0:dj1] = x[..., si0:si1, sj0:sj1]
    return y


def _dir_max(m, dy, dx, n_steps):
    """Cumulative max of m over the outward ray in direction (dy,dx), window 2^n_steps."""
    s = m
    step = 1
    for _ in range(n_steps):
        s = torch.maximum(s, _shift(s, dy * step, dx * step))
        step *= 2
    return s


def _enclosure(prob_fg, enc_res, n_steps):
    """Returns f3=concat([enc, ring_open, tip]) (B,3,H,W) at prob_fg's resolution.
    Computed at a capped resolution (cost-bounded) then upsampled."""
    H, W = prob_fg.shape[-2:]
    if max(H, W) > enc_res:
        m = F.interpolate(prob_fg, size=(min(H, enc_res), min(W, enc_res)),
                          mode='bilinear', align_corners=False)
    else:
        m = prob_fg
    enc = sum(_dir_max(m, dy, dx, n_steps) for (dy, dx) in _DIRS) / len(_DIRS)
    ring_open = (1.0 - m) * enc          # enclosed background = a hole
    tip = m * (1.0 - enc)                # foreground with low enclosure = thin protruding tip
    f3 = torch.cat([enc, ring_open, tip], dim=1)
    if f3.shape[-2:] != (H, W):
        f3 = F.interpolate(f3, size=(H, W), mode='bilinear', align_corners=False)
    return f3


class EncirclementOR(BaseOR):
    """Config (configs/model.py):
        config.or_encircle = {'enc_res':128,'n_steps':6,'hidden_channels':16,'loss':{'bce':1.0}}
    """

    def __init__(self, stage_channels):
        super().__init__()
        cfg = config.or_encircle
        self.enc_res = cfg['enc_res']
        self.n_steps = cfg['n_steps']
        hid = cfg['hidden_channels']
        norm, act = config.norm, config.act

        def _proj(out_ch):
            return nn.Sequential(
                nn.Conv2d(3, hid, 1, 1, 0, bias=False),
                build_norm_layer(hid, norm), build_act_layer(act),
                nn.Conv2d(hid, out_ch, 1, 1, 0),
            )

        self.mask_heads = nn.ModuleList([nn.Conv2d(c, 1, 1, 1, 0) for c in stage_channels])
        self.stage_projs = nn.ModuleList([_proj(c) for c in stage_channels])
        self.stage_gammas = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in stage_channels])
        self.final_proj = _proj(1)
        self.final_gamma = nn.Parameter(torch.zeros(1))
        self.criterion = CompositeLoss(cfg['loss'])

    def prepare(self, x, gts, training):
        if not training:
            return None
        return {'gt': (gts > 0.5).float()}

    def _aux_label(self, gt, size_hw):
        g = F.interpolate(gt, size=size_hw, mode='bilinear', align_corners=False)
        return _enclosure((g > 0.5).float(), self.enc_res, self.n_steps)

    def forward_stage(self, stage_idx, feat, ms_out, ctx, training):
        prob = self.mask_heads[stage_idx](feat).sigmoid()
        f3 = _enclosure(prob, self.enc_res, self.n_steps)
        refined = feat + self.stage_gammas[stage_idx] * self.stage_projs[stage_idx](f3)
        aux = None
        if training and ctx is not None:
            aux = {'origin': 'stage', 'pred': f3, 'label': self._aux_label(ctx['gt'], feat.shape[-2:])}
        return refined, aux

    def forward_final(self, pred_logit, ctx, training, image=None):
        f3 = _enclosure(pred_logit.sigmoid(), self.enc_res, self.n_steps)
        refined = pred_logit + self.final_gamma * self.final_proj(f3)
        aux = None
        if training and ctx is not None:
            aux = {'origin': 'final', 'pred': f3, 'label': self._aux_label(ctx['gt'], pred_logit.shape[-2:])}
        return refined, aux

    def compute_loss(self, collected_auxes):
        total = torch.zeros((), device=next(self.parameters()).device)
        sub = {}
        for aux in collected_auxes:
            _loss, _dict = self.criterion(aux['pred'], aux['label'])
            total = total + _loss
            for k, v in _dict.items():
                sub[k] = sub.get(k, 0.) + v
        return total, sub
