import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.iou import IoULoss
from losses.ssim import SSIMLoss
from losses.scf import SCFLoss
from utils.data import compute_dt_chebyshev_px

from configs.config import config


class WBCELoss(nn.Module):
    """Distance-weighted BCE: weights each pixel by w(x) = exp(-DT(gt)/sigma_px).

    Boundary pixels get w≈1, interior/far-exterior pixels get small w (controlled by sigma).
    DT is Chebyshev distance to GT boundary, computed on GPU (compile-friendly, no scipy).

    Optimization: PixLoss calls this loss once per scaled_pred with the same GT. To avoid
    recomputing the DT kernel, PixLoss pre-populates `self._cached_w` once per batch and
    clears it after the loop.
    """
    def __init__(self, sigma_px=None, clip_px=None):
        super().__init__()
        self.sigma_px = sigma_px if sigma_px is not None else config.wbce_sigma_px
        self.clip_px = clip_px if clip_px is not None else config.wbce_clip_px
        self._cached_w = None

    def _compute_w(self, target):
        with torch.no_grad():
            gt_bin = (target > 0.5).float()
            dt_px = compute_dt_chebyshev_px(gt_bin, self.clip_px)
            return torch.exp(-dt_px / self.sigma_px)

    def forward(self, pred, target):
        w = self._cached_w if self._cached_w is not None else self._compute_w(target)
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        return (w * bce).mean()


loss_name_to_class = {
    'bce': nn.BCELoss,
    'wbce': WBCELoss,
    'smooth_l1': nn.SmoothL1Loss,
    'iou': IoULoss,
    'ssim': SSIMLoss,
    'mae': nn.L1Loss,
    # NOTE: ClsLoss is intentionally NOT registered — its forward(preds_list, class_gt)
    # signature is incompatible with both registry consumers (PixLoss / CompositeLoss
    # call kernel(pred, target) per scaled_pred) and would crash on the first batch.
    # trainer.py instantiates ClsLoss directly.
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
        self.lambdas_pix_last = dict(config.lambdas_pix_last)
        self.criterions_all_preds = [k for k in self.lambdas_pix_last if k not in ('ssim', 'scf')]

        self.criterions_last = {}
        for loss_name, weight in self.lambdas_pix_last.items():
            if weight > 0:
                if loss_name == 'scf':
                    self.criterions_last[loss_name] = SCFLoss(
                        variant=config.scf,
                        sim_threshold=config.scf_sim_threshold,
                        sim_power=config.scf_sim_power,
                        downsample_size=config.scf_downsample_size,
                    )
                else:
                    self.criterions_last[loss_name] = loss_name_to_class[loss_name]()

    def step(self, current_step, total_steps):
        """Notify losses of training progress for dynamic scheduling (e.g., curriculum learning).

        Reserved hook for future progress-aware losses (annealing / curriculum weights).
        No current criterion implements step(), so this loop is a no-op — kept intentionally
        so that such a loss only needs to add a step() method to plug in here.
        """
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

        # Precompute DT-based weight once per batch so WBCELoss (called len(scaled_preds)
        # times with the same gt) does not recompute the DT kernel per call.
        # Numerically identical to uncached path.
        wbce_criterions = [c for c in self.criterions_last.values() if isinstance(c, WBCELoss)]
        for wbce in wbce_criterions:
            wbce._cached_w = wbce._compute_w(gt)

        try:
            for idx_scaled_pred, pred_lvl in enumerate(scaled_preds):
                if pred_lvl.shape != gt.shape:
                    pred_lvl = nn.functional.interpolate(pred_lvl, size=gt.shape[2:], mode='bilinear', align_corners=True)
                pred_lvl = pred_lvl.sigmoid()
                for criterion_name, criterion in self.criterions_last.items():
                    if criterion_name == 'scf':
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
        finally:
            for wbce in wbce_criterions:
                wbce._cached_w = None

        return loss, loss_dict
