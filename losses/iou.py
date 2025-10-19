import torch
import torch.nn as nn


class IoULoss(nn.Module):
    def __init__(self):
        super(IoULoss, self).__init__()

    def forward(self, pred, target):
        b = pred.shape[0]
        IoU = 0.0
        for i in range(0, b):
            # compute the IoU of the foreground
            Iand1 = torch.sum(target[i, :, :, :] * pred[i, :, :, :])
            Ior1 = torch.sum(target[i, :, :, :]) + torch.sum(pred[i, :, :, :]) - Iand1
            IoU1 = Iand1 / Ior1
            # IoU loss is (1-IoU1)
            IoU = IoU + (1-IoU1)
        # return IoU/b
        return IoU


class PatchIoULoss(nn.Module):
    def __init__(self, patch_size=64):
        super(PatchIoULoss, self).__init__()
        self.iou_loss = IoULoss()
        self.patch_size = patch_size

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W)
            target: (B, C, H, W)
        """
        B, C, H, W = target.shape
        win_y = win_x = self.patch_size
        
        losses = []
        for anchor_y in range(0, H, win_y):
            for anchor_x in range(0, W, win_x):
                patch_pred = pred[:, :, anchor_y:anchor_y+win_y, anchor_x:anchor_x+win_x]
                patch_target = target[:, :, anchor_y:anchor_y+win_y, anchor_x:anchor_x+win_x]
                
                if patch_pred.numel() > 0:
                    patch_loss = self.iou_loss(patch_pred, patch_target)
                    losses.append(patch_loss)
        
        if len(losses) == 0:
            return torch.tensor(0., device=pred.device, requires_grad=True)

        return torch.stack(losses).mean()
