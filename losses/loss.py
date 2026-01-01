import torch.nn as nn

from losses.iou import IoULoss, PatchIoULoss
from losses.ssim import SSIMLoss
from losses.ot import DynamicOTBoundaryLoss, DynamicOTRegionLoss, DynamicHybridOTLoss
from losses.structure import StructureLoss
from losses.cnt import ContourLoss
from losses.reg import ThrReg_loss
from losses.cls import ClsLoss
from losses.dice import DiceLoss
from losses.focal import FocalLoss

from configs.config import config


loss_name_to_class = {
    'bce': nn.BCELoss,
    'iou': IoULoss,
    'iou_patch': PatchIoULoss,
    'ssim': SSIMLoss,
    'mae': nn.L1Loss,
    'mse': nn.MSELoss,
    'reg': ThrReg_loss,
    'cnt': ContourLoss,
    'structure': StructureLoss,
    'cls': ClsLoss,
    'ot': (DynamicOTBoundaryLoss, DynamicOTRegionLoss, DynamicHybridOTLoss)[0],
    'dice': DiceLoss,
    'focal': FocalLoss,
}


class PixLoss(nn.Module):
    """
    Pixel loss for each map output.
    """
    def __init__(self):
        super(PixLoss, self).__init__()
        self.config = config
        self.lambdas_pix_last = self.config.lambdas_pix_last
        self.criterions_all_preds = list(set(self.lambdas_pix_last) - {'ssim', 'structure', 'cnt', 'ot'})

        self.criterions_last = {}
        for loss_name in self.lambdas_pix_last.keys():
            if self.lambdas_pix_last.get(loss_name, 0) > 0:
                self.criterions_last[loss_name] = loss_name_to_class[loss_name]()

    def step(self, current_step, total_steps):
        """
        Forward the step call to any sub-loss that supports it (e.g., DynamicOTBoundaryLoss).
        """
        for criterion_name, criterion in self.criterions_last.items():
            if hasattr(criterion, 'step'):
                criterion.step(current_step, total_steps)

    def adapt_losses_for_more_refined_training(self, ft_dict_scales={'iou': 1.0, 'ot': 1.0, 'ssim': 0.5}):
        """
        Adapt losses for more refined training in the last few epochs.
        """
        for k in self.lambdas_pix_last:
            if k in ft_dict_scales:
                self.lambdas_pix_last[k] *= ft_dict_scales[k]
            else:
                self.lambdas_pix_last[k] = 0.0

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
                if idx_scaled_pred != len(scaled_preds) - 1 and criterion_name not in self.criterions_all_preds and self.lambdas_pix_last[criterion_name] > 0:
                    continue
                _loss = criterion(pred_lvl, gt) * self.lambdas_pix_last[criterion_name] * lambda_loss * pix_loss_lambda
                loss += _loss
                loss_dict[criterion_name] = loss_dict.get(criterion_name, 0.) + _loss.item() / len(scaled_preds)
                # print(criterion_name, _loss.item())
        return loss, loss_dict


class CompositeLoss(nn.Module):
    def __init__(self, loss_dict):
        """
        Args:
            loss_dict: {'loss_name': (loss_module, weight)}
        """
        super(CompositeLoss, self).__init__()
        self.weights = {}
        self.losses = nn.ModuleDict()

        for loss_name, weight in loss_dict.items():
            if weight > 0:
                self.losses[loss_name] = loss_name_to_class[loss_name]()
                self.weights[loss_name] = weight

    def forward(self, pred, target):
        total_loss = 0
        loss_dict = {}
        for loss_name, loss_func in self.losses.items():
            loss_val = loss_func(pred, target)
            weighted_loss = loss_val * self.weights[loss_name]
            total_loss += weighted_loss
            loss_dict[loss_name] = weighted_loss.item()

        return total_loss, loss_dict
