import torch
import torch.nn as nn
import torch.nn.functional as F


class SCFLoss(nn.Module):
    """Semantically Consistent Foreground (SCF) loss.

    Penalizes a predicted mask whose FG/BG partition disagrees with the
    DINOv3 feature-space clustering on the same image.

    Variants (with m = downsampled sigmoid mask, f = L2-normalized backbone
    features, d_ij = 1 - cos(f_i, f_j)):
      - 'legacy':    Σ m_i m_j d_ij² / Σ m_i m_j d_ij   (historical, tail-biased;
                                                         retained for reproducibility)
      - 'nobias':    Σ m_i m_j d_ij  / Σ m_i m_j        (unbiased E[d | fg])
      - 'laplacian': Σ W_ij (m_i - m_j)² / Σ W_ij,
                     W_ij = relu(cos(f_i, f_j) - τ)^p   (symmetric; recommended)

    bb_feat is detached — the loss only shapes the mask.
    """

    def __init__(self, variant='laplacian', sim_threshold=0.3, sim_power=1, downsample_size=64):
        super().__init__()
        assert variant in ('legacy', 'nobias', 'laplacian'), f'unknown SCF variant: {variant}'
        self.variant = variant
        self.sim_threshold = sim_threshold
        self.sim_power = sim_power
        self.downsample_size = downsample_size

    def forward(self, pred_mask, bb_feat):
        """
        Args:
            pred_mask: (B, 1, H, W) sigmoid-activated predicted mask
            bb_feat:   (B, C, Hf, Wf) backbone features (will be detached)
        """
        bb_feat = bb_feat.detach()
        ds = self.downsample_size

        feat_ds = F.interpolate(bb_feat, size=(ds, ds), mode='bilinear', align_corners=True)
        mask_ds = F.interpolate(pred_mask, size=(ds, ds), mode='bilinear', align_corners=True)

        B, C, H, W = feat_ds.shape
        N = H * W

        feat_flat = F.normalize(feat_ds, dim=1).reshape(B, C, N)      # (B, C, N)
        mask_flat = mask_ds.reshape(B, N)                             # (B, N)
        cos_sim = torch.bmm(feat_flat.transpose(1, 2), feat_flat)     # (B, N, N)

        eps = 1e-6
        if self.variant == 'laplacian':
            w_pair = (cos_sim - self.sim_threshold).clamp(min=0.0)
            if self.sim_power != 1:
                w_pair = w_pair.pow(self.sim_power)
            diff_sq = (mask_flat.unsqueeze(2) - mask_flat.unsqueeze(1)).pow(2)  # (B, N, N)
            num = (w_pair * diff_sq).sum(dim=(1, 2))
            den = w_pair.sum(dim=(1, 2)) + eps
            return (num / den).mean()

        fg_pairs = mask_flat.unsqueeze(2) * mask_flat.unsqueeze(1)    # (B, N, N)
        d_ij = 1.0 - cos_sim                                          # (B, N, N)

        if self.variant == 'legacy':
            hard_weight = fg_pairs * d_ij
            num = (hard_weight * d_ij).sum(dim=(1, 2))
            den = hard_weight.sum(dim=(1, 2)) + eps
            return (num / den).mean()

        # nobias
        num = (fg_pairs * d_ij).sum(dim=(1, 2))
        den = fg_pairs.sum(dim=(1, 2)) + eps
        return (num / den).mean()
