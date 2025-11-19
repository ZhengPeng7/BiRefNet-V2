import torch
import torch.nn as nn


class IoULoss(nn.Module):
    def __init__(self):
        super(IoULoss, self).__init__()

    def forward(self, pred, target):
        b = pred.shape[0]
        IoU = 0.0
        for idx_sample in range(0, b):
            # compute the IoU of the foreground
            Iand1 = torch.sum(target[idx_sample, :, :, :] * pred[idx_sample, :, :, :])
            Ior1 = torch.sum(target[idx_sample, :, :, :]) + torch.sum(pred[idx_sample, :, :, :]) - Iand1
            IoU1 = Iand1 / Ior1
            # IoU loss is (1-IoU1)
            IoU = IoU + (1 - IoU1)
        # return IoU/b
        return IoU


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
