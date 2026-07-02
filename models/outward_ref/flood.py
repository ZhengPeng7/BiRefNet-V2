"""FloodReachOR: border-seeded differentiable background flood-fill (config.out_ref == 'flood').

Decomposes the predicted background into REACHABLE-from-image-border vs ENCLOSED (a hole). The
enclosed-bg channel directly marks openwork lattice gaps — DIS failure #1 (confidently-filled
holes) — a topological signal NO existing loss/module computes, and it is computable from the
prediction alone at inference. Used as a PURE architectural injection (round-2: adding aux
supervision on the flood field hurt; the unsupervised injection is the validated config).

Geodesic dilation (thin 3x3 structuring element + clamp by background prob) propagates background
reachability inward from the 1px image border; it cannot cross a foreground bar (clamp ~0 there), so
a gap surrounded by FG stays UN-reached -> flagged as enclosed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import config
from ..modules.utils import build_norm_layer, build_act_layer
from .base import BaseOR


def _border_seed(b):
    m = torch.zeros_like(b)
    m[..., 0, :] = 1.0
    m[..., -1, :] = 1.0
    m[..., :, 0] = 1.0
    m[..., :, -1] = 1.0
    return b * m


def _flood(b, K):
    """Geodesic dilation from the border, clamped by b (soft background prob). Thin 3x3 element
    means a >=1px foreground bar (b~0) blocks propagation -> no leak through FG."""
    r = _border_seed(b)
    for _ in range(K):
        r = torch.minimum(b, F.max_pool2d(r, kernel_size=3, stride=1, padding=1))
    return r


def _reach_enclosed(prob_fg, flood_res, K):
    """Returns d=concat([reachable_bg, enclosed_bg]) (B,2,H,W) at prob_fg's resolution.
    Flood runs at a capped resolution (cost-bounded, topology is coarse) then upsampled."""
    H, W = prob_fg.shape[-2:]
    if max(H, W) > flood_res:
        small = F.interpolate(prob_fg, size=(min(H, flood_res), min(W, flood_res)),
                              mode='bilinear', align_corners=False)
    else:
        small = prob_fg
    b = 1.0 - small
    r = _flood(b, K)
    enclosed = F.relu(b - r)
    d = torch.cat([r, enclosed], dim=1)
    if d.shape[-2:] != (H, W):
        d = F.interpolate(d, size=(H, W), mode='bilinear', align_corners=False)
    return d


class FloodReachOR(BaseOR):
    """Pure-injection geodesic-reachability OR. Config (configs/model.py):
        config.or_flood = {'flood_res':64,'K':64,'hidden_channels':16}
    The injection params train through the main pixel loss (gamma init 0 → identity at start).
    """

    def __init__(self, stage_channels):
        super().__init__()
        cfg = config.or_flood
        self.flood_res = cfg['flood_res']
        self.K = cfg['K']
        hid = cfg['hidden_channels']
        norm, act = config.norm, config.act

        def _proj(out_ch):
            return nn.Sequential(
                nn.Conv2d(2, hid, 1, 1, 0, bias=False),
                build_norm_layer(hid, norm), build_act_layer(act),
                nn.Conv2d(hid, out_ch, 1, 1, 0),
            )

        self.mask_heads = nn.ModuleList([nn.Conv2d(c, 1, 1, 1, 0) for c in stage_channels])
        self.stage_projs = nn.ModuleList([_proj(c) for c in stage_channels])
        self.stage_gammas = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in stage_channels])
        self.final_proj = _proj(1)
        self.final_gamma = nn.Parameter(torch.zeros(1))

    def prepare(self, x, gts, training):
        return None  # pure injection: no supervision context needed

    def forward_stage(self, stage_idx, feat, ms_out, ctx, training):
        prob = self.mask_heads[stage_idx](feat).sigmoid()
        d_pred = _reach_enclosed(prob, self.flood_res, self.K)
        refined = feat + self.stage_gammas[stage_idx] * self.stage_projs[stage_idx](d_pred)
        return refined, None

    def forward_final(self, pred_logit, ctx, training, image=None):
        d_pred = _reach_enclosed(pred_logit.sigmoid(), self.flood_res, self.K)
        refined = pred_logit + self.final_gamma * self.final_proj(d_pred)
        return refined, None

    def compute_loss(self, collected_auxes):
        return torch.zeros((), device=next(self.parameters()).device), {}
