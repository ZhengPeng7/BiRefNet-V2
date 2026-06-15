class ConfigLoss:
    def __init__(self, base) -> None:
        # Semantically Consistent Foreground (SCF): regularizes the mask so its FG/BG
        # partition aligns with DINOv3 feature-space clustering.
        #   - None:        disabled
        #   - 'legacy':    historical pixel-affinity form (tail-biased, can't descend;
        #                  kept for reproducibility — do not use in new work)
        #   - 'nobias':    unbiased E[d | fg] — removes tail-bias (ablation)
        #   - 'laplacian': symmetric graph-Laplacian
        #   - 'proto':     directional anti-leak vs soft FG prototype (O(N))
        self.scf = [None, 'legacy', 'nobias', 'laplacian', 'proto'][3]
        self.scf_sim_threshold = 0.3        # τ; only used by 'laplacian'
        self.scf_sim_power = 1               # p; only used by 'laplacian'
        self.scf_downsample_size = 64        # matches DINOv3-L patch grid at 1024 input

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
                'scf': 7 * bool(self.scf),
            }
        else:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'ssim': 10 * 1,
                'mae': 100 * 1,
                'scf': 7 * bool(self.scf),
            }

        # Loss weights for classification losses
        self.lambdas_cls = {
            'ce': 5.0
        }
