import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation tasks.
    """
    def __init__(self, eps=1e-6, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.eps = eps
        self.smooth = smooth

    def forward(self, pred, target):
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth + self.eps)
        return (1 - dice).mean()
