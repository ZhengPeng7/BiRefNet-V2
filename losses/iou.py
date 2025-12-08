import torch
import torch.nn as nn


class IoULoss(nn.Module):
    def __init__(self):
        super(IoULoss, self).__init__()

    def forward(self, pred, target):
        # pred, target: [B, 1, H, W]
        inter = (pred * target).sum(dim=(1, 2, 3))
        union = (pred + target).sum(dim=(1, 2, 3)) - inter
        iou = (inter + 1e-6) / (union + 1e-6)
        return 1 - iou.mean()


class PatchIoULoss(nn.Module):
    def __init__(self):
        super(PatchIoULoss, self).__init__()

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W)
            target: (B, 1, H, W)
        """
        b, c, h, w = pred.shape
        patch_h, patch_w = h // 4, w // 4

        pred_patches = pred.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)
        target_patches = target.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)

        pred_patches = pred_patches.contiguous().view(-1, c, patch_h, patch_w)
        target_patches = target_patches.contiguous().view(-1, c, patch_h, patch_w)

        smooth = 1.0
        intersection = (pred_patches * target_patches).sum(dim=(1, 2, 3))
        total = (pred_patches + target_patches).sum(dim=(1, 2, 3))
        union = total - intersection

        iou = (intersection + smooth) / (union + smooth)
        return 1 - iou.mean()
