class ConfigLoss:
    def __init__(self, base) -> None:
        # SCF loss removed 2026-06-21: no robust gain across frozen/unfreeze waves (DINOv3 cosine
        # affinity cannot separate leakage from FG); diagnostic tools kept under tools/.

        # WBCE global hyperparameters (used whenever 'wbce' appears in any loss dict below).
        self.wbce_sigma_px = 30
        self.wbce_clip_px = 50

        # OR loss lives in its strategy config (e.g. config.or_gradient['loss'], configs/model.py).

        # Pixel-level loss weights. Ablation 2026-04: OT/BoundaryClosure/Structure/Contour/Dice/
        #   Focal/PatchIoU/MAE/MSE/ThrReg all <= baseline .926 -> removed, don't re-add casually.
        if base.task not in ['Matting']:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'iou': 2 * 1,
                'ssim': 400 * 1,
            }
        else:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'ssim': 10 * 1,
                'mae': 100 * 1,
            }
