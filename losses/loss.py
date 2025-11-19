import torch.nn as nn

from losses.iou import IoULoss, PatchIoULoss
from losses.ssim import SSIMLoss
from losses.ot import OTBoundaryLoss
from losses.structure import StructureLoss
from losses.cnt import ContourLoss
from losses.reg import ThrReg_loss
from losses.cls import ClsLoss

from configs.config import config


class PixLoss(nn.Module):
    """
    Pixel loss for each map output.
    """
    def __init__(self):
        super(PixLoss, self).__init__()
        self.config = config
        self.lambdas_pix_last = self.config.lambdas_pix_last
        self.criterions_all_preds = list(set(self.lambdas_pix_last) - {'ssim', 'structure', 'cnt', 'ot_boundary'})

        self.criterions_last = {}
        if self.lambdas_pix_last.get('bce', 0):
            self.criterions_last['bce'] = nn.BCELoss()
        if self.lambdas_pix_last.get('iou', 0):
            self.criterions_last['iou'] = IoULoss()
        if self.lambdas_pix_last.get('iou_patch', 0):
            self.criterions_last['iou_patch'] = PatchIoULoss()
        if self.lambdas_pix_last.get('ssim', 0):
            self.criterions_last['ssim'] = SSIMLoss()
        if self.lambdas_pix_last.get('mae', 0):
            self.criterions_last['mae'] = nn.L1Loss()
        if self.lambdas_pix_last.get('mse', 0):
            self.criterions_last['mse'] = nn.MSELoss()
        if self.lambdas_pix_last.get('reg', 0):
            self.criterions_last['reg'] = ThrReg_loss()
        if self.lambdas_pix_last.get('cnt', 0):
            self.criterions_last['cnt'] = ContourLoss()
        if self.lambdas_pix_last.get('structure', 0):
            self.criterions_last['structure'] = StructureLoss()
        if self.lambdas_pix_last.get('ot_boundary', 0):
            self.criterions_last['ot_boundary'] = OTBoundaryLoss(
                scaling=0.5,
                blur=0.01,
                max_samples=2**12,
                sampling_ratio=0.8,
            )

    def forward(self, scaled_preds, gt, pix_loss_lambda=1.0):
        loss = 0.
        loss_dict = {}
        for idx_scaled_pred, pred_lvl in enumerate(scaled_preds):
            # May give non-last supervision fewer weights.
            lambda_loss = 1.0 if idx_scaled_pred == len(scaled_preds) - 1 else 1.0 * 1.0
            if pred_lvl.shape != gt.shape:
                pred_lvl = nn.functional.interpolate(pred_lvl, size=gt.shape[2:], mode='bilinear', align_corners=True)
            pred_lvl = pred_lvl.sigmoid()
            for criterion_name, criterion in self.criterions_last.items():
                # check the logic of applying loss to all preds or only last pred!
                if idx_scaled_pred != len(scaled_preds) - 1 and criterion_name not in self.criterions_all_preds:
                    continue
                _loss = criterion(pred_lvl, gt) * self.lambdas_pix_last[criterion_name] * lambda_loss * pix_loss_lambda
                loss += _loss
                loss_dict[criterion_name] = loss_dict.get(criterion_name, 0.) + _loss.item() / len(scaled_preds)
                # print(criterion_name, _loss.item())
        return loss, loss_dict
