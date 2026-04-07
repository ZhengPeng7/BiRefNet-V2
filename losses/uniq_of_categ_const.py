import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelAffinityLoss(nn.Module):
    """Pixel-pair affinity consistency loss.

    Penalizes predicted foreground regions where pixel pairs have low
    cosine similarity in backbone feature space. Operates at downsampled
    resolution for efficiency.
    """

    def __init__(self, downsample_size=64):
        super().__init__()
        self.downsample_size = downsample_size

    def forward(self, pred_mask, bb_feat):
        """
        Args:
            pred_mask: (B, 1, H, W) sigmoid-activated predicted mask
            bb_feat:   (B, C, Hf, Wf) frozen backbone features (detached)
        """
        bb_feat = bb_feat.detach()
        ds = self.downsample_size

        # Downsample both to manageable resolution
        feat_ds = F.interpolate(bb_feat, size=(ds, ds), mode='bilinear', align_corners=True)
        mask_ds = F.interpolate(pred_mask, size=(ds, ds), mode='bilinear', align_corners=True)

        B, C, H, W = feat_ds.shape
        N = H * W

        # L2 normalize and flatten
        feat_flat = F.normalize(feat_ds, dim=1).reshape(B, C, N)  # (B, C, N)
        mask_flat = mask_ds.reshape(B, N)                          # (B, N)

        # Cosine similarity matrix
        affinity = torch.bmm(feat_flat.transpose(1, 2), feat_flat)  # (B, N, N)

        # Foreground pair weights (outer product of masks)
        fg_pairs = mask_flat.unsqueeze(2) * mask_flat.unsqueeze(1)  # (B, N, N)

        # Hard mining: weight by fg confidence AND semantic inconsistency jointly
        inconsistency = 1.0 - affinity                              # (B, N, N)
        hard_weight = fg_pairs * inconsistency                      # (B, N, N) high when: both fg + semantically different

        eps = 1e-6
        hard_weight_sum = hard_weight.sum(dim=(1, 2)) + eps        # (B,)
        loss = (hard_weight * inconsistency).sum(dim=(1, 2)) / hard_weight_sum  # (B,)

        return loss.mean()
