import torch.nn as nn


class IoULoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        inter = (pred * target).sum(dim=(1, 2, 3))
        union = (pred + target).sum(dim=(1, 2, 3)) - inter
        iou = (inter + 1e-6) / (union + 1e-6)
        return 1 - iou.mean()
