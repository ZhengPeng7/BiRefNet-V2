class ConfigLoss:
    def __init__(self, base) -> None:
        # Uniqueness of category constraint: penalize semantically inconsistent foreground
        self.uniq_of_categ_const = [None, 'pixel_affinity'][1]

        # Loss weights for pixel-level losses
        # Ablation (2026-04, exps-final_ablation/): the following losses were tested and removed —
        #   OT loss (.922), BoundaryClosureLoss (.922), StructureLoss (.920), ContourLoss (.925),
        #   DiceLoss (.923), FocalLoss (.922), PatchIoULoss, MAE, MSE, ThrReg — all ≤ baseline .926.
        if base.task not in ['Matting']:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'iou': 4 * 1,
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
