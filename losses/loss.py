import torch.nn as nn

from losses.iou import IoULoss
from losses.ssim import SSIMLoss
from losses.cls import ClsLoss
from losses.uniq_of_categ_const import PixelAffinityLoss

from configs.config import config

_uniq_of_categ_const_cls = {
    'pixel_affinity': PixelAffinityLoss,
}


loss_name_to_class = {
    'bce': nn.BCELoss,
    'iou': IoULoss,
    'ssim': SSIMLoss,
    'mae': nn.L1Loss,
    'cls': ClsLoss,
}


class CompositeLoss(nn.Module):
    def __init__(self, loss_dict):
        super().__init__()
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


class PixLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambdas_pix_last = config.lambdas_pix_last
        self.criterions_all_preds = list(set(self.lambdas_pix_last) - {'ssim', 'uniq_of_categ_const'})

        self.criterions_last = {}
        for loss_name, weight in self.lambdas_pix_last.items():
            if weight > 0:
                if loss_name == 'uniq_of_categ_const':
                    self.criterions_last[loss_name] = _uniq_of_categ_const_cls[config.uniq_of_categ_const]()
                else:
                    self.criterions_last[loss_name] = loss_name_to_class[loss_name]()

    def step(self, current_step, total_steps):
        """Notify losses of training progress for dynamic scheduling (e.g., curriculum learning)."""
        for criterion_name, criterion in self.criterions_last.items():
            if hasattr(criterion, 'step'):
                criterion.step(current_step, total_steps)

    def adapt_losses_for_refined_training(self, refine_last_dict_scales):
        for k in self.lambdas_pix_last:
            if k in refine_last_dict_scales:
                self.lambdas_pix_last[k] *= refine_last_dict_scales[k]
            else:
                self.lambdas_pix_last[k] = 0.0

    def forward(self, scaled_preds, gt, pix_loss_lambda=1.0, bb_feat=None):
        loss = 0.
        loss_dict = {}

        for idx_scaled_pred, pred_lvl in enumerate(scaled_preds):
            if pred_lvl.shape != gt.shape:
                pred_lvl = nn.functional.interpolate(pred_lvl, size=gt.shape[2:], mode='bilinear', align_corners=True)
            pred_lvl = pred_lvl.sigmoid()
            for criterion_name, criterion in self.criterions_last.items():
                if criterion_name == 'uniq_of_categ_const':
                    # Only apply to last prediction, requires backbone features
                    if idx_scaled_pred == len(scaled_preds) - 1 and bb_feat is not None:
                        _loss = criterion(pred_lvl, bb_feat) * self.lambdas_pix_last[criterion_name] * pix_loss_lambda
                        loss += _loss
                        loss_dict[criterion_name] = _loss.item()
                    continue
                if idx_scaled_pred != len(scaled_preds) - 1 and criterion_name not in self.criterions_all_preds and self.lambdas_pix_last[criterion_name] > 0:
                    continue
                _loss = criterion(pred_lvl, gt) * self.lambdas_pix_last[criterion_name] * pix_loss_lambda
                loss += _loss
                loss_dict[criterion_name] = loss_dict.get(criterion_name, 0.) + _loss.item() / len(scaled_preds)

        return loss, loss_dict
