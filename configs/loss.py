class ConfigLoss:
    def __init__(self, base) -> None:
        # Uniqueness of category constraint: penalize semantically inconsistent foreground
        self.uniq_of_categ_const = [None, 'pixel_affinity'][1]

        # WBCE global hyperparameters (used whenever 'wbce' appears in any loss dict below).
        self.wbce_sigma_px = 30
        self.wbce_clip_px = 50

        # OutwardReference loss composition: dict of {loss_name: weight}, routed through
        # loss_name_to_class. Supports any mix, e.g. {'bce': 1.0}, {'wbce': 1.0},
        # or {'bce': 0.5, 'wbce': 0.5}. Default = original BCE.
        self.or_loss = {'bce': 1.0}

        # Loss weights for pixel-level losses
        # Ablation (2026-04, exps-final_ablation/): the following losses were tested and removed —
        #   OT loss (.922), BoundaryClosureLoss (.922), StructureLoss (.920), ContourLoss (.925),
        #   DiceLoss (.923), FocalLoss (.922), PatchIoULoss, MAE, MSE, ThrReg — all ≤ baseline .926.
        if base.task not in ['Matting']:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'iou': 2 * 1,
                'ssim': 400 * 1,
                'uniq_of_categ_const': 7 * bool(self.uniq_of_categ_const),
            }
        else:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'ssim': 10 * 1,
                'mae': 100 * 1,
                'uniq_of_categ_const': 7 * bool(self.uniq_of_categ_const),
            }

        # Loss weights for classification losses
        self.lambdas_cls = {
            'ce': 5.0
        }
