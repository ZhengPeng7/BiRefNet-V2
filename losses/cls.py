import torch.nn as nn
from configs.config import config


class ClsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambdas_cls = config.lambdas_cls
        self.ce = nn.CrossEntropyLoss()

    def forward(self, preds, gt):
        loss = 0.
        for pred_lvl in preds:
            if pred_lvl is None:
                continue
            loss += self.ce(pred_lvl, gt) * self.lambdas_cls['ce']
        return loss
