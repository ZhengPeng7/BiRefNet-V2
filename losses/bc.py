import torch.nn as nn
import torch.nn.functional as F


class BoundaryClosureLoss(nn.Module):
    def __init__(self, kernel_size=11, tolerance_dilation=5):
        super().__init__()
        self.kernel_size = kernel_size
        self.tolerance_dilation = tolerance_dilation

    def _extract_boundary(self, mask):
        padding = self.kernel_size // 2
        dilated = F.max_pool2d(mask, self.kernel_size, stride=1, padding=padding)
        eroded = -F.max_pool2d(-mask, self.kernel_size, stride=1, padding=padding)
        return dilated - eroded

    def _dilate(self, mask, kernel_size):
        padding = kernel_size // 2
        return F.max_pool2d(mask, kernel_size, stride=1, padding=padding)

    def forward(self, pred, gt):
        pred_boundary = self._extract_boundary(pred)
        gt_boundary = self._extract_boundary(gt)
        gt_boundary_zone = self._dilate(gt_boundary, self.tolerance_dilation)

        outside_loss = (pred_boundary * (1 - gt_boundary_zone)).mean()
        missing_loss = (gt_boundary * (1 - pred_boundary)).mean()

        return outside_loss + missing_loss
