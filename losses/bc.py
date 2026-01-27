import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryClosureLoss(nn.Module):
    """
    Penalizes predictions where the boundary is not closed or misaligned with GT boundary.

    This loss encourages the model to produce clean, closed boundaries by:
    1. Extracting boundaries from both prediction and GT using morphological operations
    2. Penalizing prediction boundaries that fall outside the GT boundary tolerance zone
    3. Penalizing gaps/holes in the prediction boundary
    """
    def __init__(self, kernel_size=11, tolerance_dilation=5):
        """
        Args:
            kernel_size: Size of the morphological kernel for boundary extraction
            tolerance_dilation: How much to dilate GT boundary to create tolerance zone
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.tolerance_dilation = tolerance_dilation

        # Create morphological kernel
        kernel = torch.ones(1, 1, kernel_size, kernel_size)
        self.register_buffer('kernel', kernel)

        # Create tolerance kernel (smaller for precise boundary matching)
        tol_kernel = torch.ones(1, 1, tolerance_dilation, tolerance_dilation)
        self.register_buffer('tol_kernel', tol_kernel)

    def _extract_boundary(self, mask):
        """Extract boundary using morphological gradient (dilation - erosion)."""
        padding = self.kernel_size // 2

        # Dilation: max pooling
        dilated = F.max_pool2d(mask, self.kernel_size, stride=1, padding=padding)

        # Erosion: negative max pooling of negative
        eroded = -F.max_pool2d(-mask, self.kernel_size, stride=1, padding=padding)

        # Morphological gradient = dilation - erosion
        boundary = dilated - eroded

        return boundary

    def _dilate(self, mask, kernel_size):
        """Dilate mask using max pooling."""
        padding = kernel_size // 2
        return F.max_pool2d(mask, kernel_size, stride=1, padding=padding)

    def forward(self, pred, gt):
        """
        Args:
            pred: Predicted mask [B, 1, H, W], values in [0, 1]
            gt: Ground truth mask [B, 1, H, W], values in [0, 1]

        Returns:
            Boundary closure loss (scalar tensor)
        """
        # Extract boundaries
        pred_boundary = self._extract_boundary(pred)
        gt_boundary = self._extract_boundary(gt)

        # Create GT boundary tolerance zone (dilated GT boundary)
        gt_boundary_zone = self._dilate(gt_boundary, self.tolerance_dilation)

        # Loss 1: Penalize pred boundary outside GT tolerance zone
        # pred_boundary should be within gt_boundary_zone
        outside_zone = pred_boundary * (1 - gt_boundary_zone)
        outside_loss = outside_zone.mean()

        # Loss 2: Penalize missing GT boundary in prediction
        # Where GT has boundary, pred should also have boundary
        missing_boundary = gt_boundary * (1 - pred_boundary)
        missing_loss = missing_boundary.mean()

        # Combined loss (weighted equally)
        loss = outside_loss + missing_loss

        return loss
