import torch
import torch.nn as nn


class ThrReg_loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt=None):
        return torch.mean(1 - (pred ** 2 + (pred - 1) ** 2))
