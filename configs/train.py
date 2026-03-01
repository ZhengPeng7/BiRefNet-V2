import math


class ConfigTrain:
    def __init__(self, base) -> None:
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]
        self.epoch_st = 1
        self.grad_clip_norm = 1.0

        # LR schedule: list of phase dicts, combined via SequentialLR.
        # Phase dict keys:
        #   'type'   (str):  LinearLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, ConstantLR, PolynomialLR
        #   'epochs' (str|int|float|omitted):
        #       'warmup' → args.warmup_epochs;  int → exact epochs;
        #       float in (0,1) → fraction of remaining epochs after all fixed-duration phases;
        #       omitted → all remaining epochs (must be the last phase).
        #   Other keys → passed directly to the scheduler constructor.
        # On resume (epoch_st > 1): warmup phases are skipped, remaining phases are rebuilt proportionally.
        self.lr_schedule = [
            # 0: Warmup + Cosine (default, original behavior)
            [
                {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': 0.1},
                {'type': 'CosineAnnealingLR', 'eta_min': 1e-5},
            ],
            # 1: WSD — Warmup + Stable(80%) + Cosine Decay
            [
                {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': 0.1},
                {'type': 'ConstantLR', 'epochs': 0.8, 'factor': 1.0},
                {'type': 'CosineAnnealingLR', 'eta_min': 1e-5},
            ],
            # 2: Warmup + Linear Anneal
            [
                {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': 0.1},
                {'type': 'LinearLR', 'start_factor': 1.0, 'eta_min': 1e-5},
            ],
            # 3: Warmup + Cosine Restarts (3 cycles)
            [
                {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': 0.1},
                {'type': 'CosineAnnealingWarmRestarts', 'n_cycles': 3, 'eta_min': 1e-5},
            ],
            # 4: Warmup + Polynomial Decay (power=2, slower initial decay)
            [
                {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': 0.1},
                {'type': 'PolynomialLR', 'power': 2.0, 'eta_min': 1e-5},
            ],
        ][0]

        self.refined_last_epochs = 0
        self.refine_last_dict_scales = {'bce': 0.2, 'iou': 2.0, 'ot': 0, 'ssim': 0.5}
