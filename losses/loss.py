import torch.nn as nn

from losses.iou import IoULoss, PatchIoULoss
from losses.ssim import SSIMLoss
from losses.ot import DynamicOTBoundaryLoss, DynamicOTRegionLoss, DynamicHybridOTLoss, MultiScaleOTLoss
from losses.structure import StructureLoss
from losses.cnt import ContourLoss
from losses.reg import ThrReg_loss
from losses.cls import ClsLoss
from losses.dice import DiceLoss
from losses.focal import FocalLoss
from losses.bc import BoundaryClosureLoss
from losses.uniq_of_categ_const import PixelAffinityLoss

from configs.config import config

_uniq_of_categ_const_cls = {
    'pixel_affinity': PixelAffinityLoss,
}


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
    'ot': DynamicOTBoundaryLoss,
    'dice': DiceLoss,
    'focal': FocalLoss,
    'bc': BoundaryClosureLoss,
}


def _create_ot_loss(cfg):
    ot_cfg = getattr(cfg, 'ot_config', {})
    variant = ot_cfg.get('variant', 'boundary')
    use_multi_scale = ot_cfg.get('multi_scale', False)
    enhanced_boundary = ot_cfg.get('enhanced_boundary', False)

    boundary_kwargs = {}
    if enhanced_boundary:
        boundary_kwargs['boundary_mode'] = ot_cfg.get('boundary_mode', 'sobel_laplacian')
        boundary_kwargs['boundary_kernel_sizes'] = ot_cfg.get('boundary_kernel_sizes', [3, 5, 7])

    if variant == 'boundary':
        base_loss = DynamicOTBoundaryLoss(
            min_blur=ot_cfg.get('min_blur', 0.01),
            max_blur=ot_cfg.get('max_blur', 0.05),
            max_samples=ot_cfg.get('max_samples', 4096),
            sampling_ratio=ot_cfg.get('sampling_ratio', 0.8),
            **boundary_kwargs,
        )
    elif variant == 'region':
        base_loss = DynamicOTRegionLoss(
            blur=ot_cfg.get('max_blur', 0.005),
            edge_weight=ot_cfg.get('region_edge_weight', 5.0),
            num_samples=ot_cfg.get('max_samples', 4096),
            min_blur=ot_cfg.get('min_blur', 0.001),
            max_blur=ot_cfg.get('max_blur', 0.005),
            edge_mode=ot_cfg.get('region_edge_mode', 'sobel'),
            edge_kernel_size=ot_cfg.get('region_edge_kernel_size', 7),
        )
    elif variant == 'hybrid':
        base_loss = DynamicHybridOTLoss(
            transition_ratio=ot_cfg.get('hybrid_transition_ratio', 0.5),
            alpha_start=ot_cfg.get('hybrid_alpha_start', 0.3),
            alpha_end=ot_cfg.get('hybrid_alpha_end', 0.7),
        )
    else:
        base_loss = DynamicOTBoundaryLoss()

    if use_multi_scale:
        return MultiScaleOTLoss(
            base_ot_loss=base_loss,
            scale_weights=ot_cfg.get('multi_scale_weights', [0.5, 0.75, 1.0]),
        )

    return base_loss


class PixLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambdas_pix_last = config.lambdas_pix_last
        self.criterions_all_preds = list(set(self.lambdas_pix_last) - {'ssim', 'structure', 'cnt', 'ot', 'bc', 'uniq_of_categ_const'})

        self.criterions_last = {}
        for loss_name, weight in self.lambdas_pix_last.items():
            if weight > 0:
                if loss_name == 'uniq_of_categ_const':
                    self.criterions_last[loss_name] = _uniq_of_categ_const_cls[config.uniq_of_categ_const]()
                elif loss_name == 'ot':
                    self.criterions_last[loss_name] = _create_ot_loss(config)
                else:
                    self.criterions_last[loss_name] = loss_name_to_class[loss_name]()

    def step(self, current_step, total_steps):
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
