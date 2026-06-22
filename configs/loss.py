class ConfigLoss:
    def __init__(self, base) -> None:
        # SCF (Semantically Consistent Foreground) loss removed 2026-06-21 — confirmed no
        # robust maxFm gain across frozen + unfreeze waves (proto ≈ none, within noise; DINOv3
        # cos affinity cannot separate leakage from FG, connectivity-probe RED). Gain came from
        # backbone unfreeze (Vunf6) instead. Diagnostic tools kept under tools/ as research record.

        # WBCE global hyperparameters (used whenever 'wbce' appears in any loss dict below).
        self.wbce_sigma_px = 30
        self.wbce_clip_px = 50

        # OR loss now lives in its strategy-specific config (e.g. config.or_gradient['loss'])
        # in configs/model.py, so each OR strategy owns its own loss composition.

        # Loss weights for pixel-level losses
        # Ablation (2026-04, exps-final_ablation/): the following losses were tested and removed —
        #   OT loss (.922), BoundaryClosureLoss (.922), StructureLoss (.920), ContourLoss (.925),
        #   DiceLoss (.923), FocalLoss (.922), PatchIoULoss, MAE, MSE, ThrReg — all ≤ baseline .926.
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
