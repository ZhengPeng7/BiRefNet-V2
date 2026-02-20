import torch
import torch.nn as nn


class ContourLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, weight=10):
        delta_r = pred[:,:,1:,:] - pred[:,:,:-1,:]
        delta_c = pred[:,:,:,1:] - pred[:,:,:,:-1]

        delta_r = delta_r[:,:,1:,:-2]**2
        delta_c = delta_c[:,:,:-2,1:]**2
        delta_pred = torch.abs(delta_r + delta_c)

        epsilon = 1e-8
        length = torch.mean(torch.sqrt(delta_pred + epsilon))

        region_in = torch.mean(pred * (target - 1)**2)
        region_out = torch.mean((1 - pred) * target**2)

        return weight * length + region_in + region_out
