import torch
import torch.nn as nn
import torch.nn.functional as F


class SCFLoss(nn.Module):
    """Semantically Consistent Foreground (SCF) loss — 'proto' variant.

    Directional anti-leak vs the FG prototype (O(N), no N×N matrix). With
    m = downsampled sigmoid mask, f = L2-normalized backbone features, and
    p = normalize(Σ wᵢ fᵢ / Σ wᵢ) the FG prototype (w = m, or GT when proto_source='gt'),

        loss = Σ mᵢ · relu(τ − cos(fᵢ, p)) / Σ mᵢ.

    Only penalizes predicted-FG pixels (high m) whose DINOv3 feature is far from the
    prototype — it never pulls BG up or smooths across boundaries.

    Knobs (defaults = original proto on detached features):
      - detach:       True → bb_feat detached (shape the mask only). False → gradient flows into
                      the backbone (representation regularizer); the prototype is stop-grad'd as a
                      collapse guard, so only leak pixels (cos < τ) get pulled toward it. Use only
                      when the SCF feature comes from a TRAINABLE block (scf_feat='x4' + unfreeze).
      - proto_source: 'pred' → prototype weighted by the soft mask m. 'gt' → weighted by the GT
                      mask (clean anchor, uncorrupted by the mask's own leak); still penalizes m.
    """

    def __init__(self, variant='proto', sim_threshold=0.3, downsample_size=64,
                 detach=True, proto_source='pred'):
        super().__init__()
        assert variant == 'proto', f'only the proto SCF variant is supported, got: {variant}'
        assert proto_source in ('pred', 'gt'), f'unknown proto_source: {proto_source}'
        self.variant = variant
        self.sim_threshold = sim_threshold
        self.downsample_size = downsample_size
        self.detach = detach
        self.proto_source = proto_source

    def forward(self, pred_mask, bb_feat, gt=None):
        """
        Args:
            pred_mask: (B, 1, H, W) sigmoid-activated predicted mask
            bb_feat:   (B, C, Hf, Wf) backbone features (detached iff self.detach)
            gt:        (B, 1, H, W) GT mask, used only when proto_source='gt'
        """
        if self.detach:
            bb_feat = bb_feat.detach()
        ds = self.downsample_size
        feat_ds = F.interpolate(bb_feat, size=(ds, ds), mode='bilinear', align_corners=True)
        mask_ds = F.interpolate(pred_mask, size=(ds, ds), mode='bilinear', align_corners=True)
        B, C, H, W = feat_ds.shape
        N = H * W
        eps = 1e-6
        f = F.normalize(feat_ds, dim=1).reshape(B, C, N).float()          # (B, C, N) unit-norm
        m = mask_ds.reshape(B, N).float()                                # (B, N) predicted FG (penalty mask)
        if self.proto_source == 'gt' and gt is not None:
            w = F.interpolate(gt.float(), size=(ds, ds), mode='bilinear', align_corners=True).reshape(B, N)
        else:
            w = m                                                        # prototype weighting
        proto = F.normalize((f * w.unsqueeze(1)).sum(dim=2)
                            / w.sum(dim=1, keepdim=True).add(eps), dim=1)  # (B, C) FG prototype
        if not self.detach:
            proto = proto.detach()                                       # stop-grad prototype (collapse guard)
        s = torch.bmm(proto.unsqueeze(1), f).squeeze(1)                  # (B, N) cos(f_i, proto)
        leak = (self.sim_threshold - s).clamp(min=0.0)                   # relu(τ − s)
        return ((m * leak).sum(dim=1) / m.sum(dim=1).add(eps)).mean()
