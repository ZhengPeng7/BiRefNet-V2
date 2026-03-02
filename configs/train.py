import math


class ConfigTrain:
    def __init__(self, base) -> None:
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]
        self.epoch_st = 1
        self.grad_clip_norm = 1.0
        self.ema_decay = [0, 0.999, 0.9999][0]      # 0 to disable EMA

        # Reusable LR schedule phases
        start_factor, eta_min = 0.1, 1e-6
        _warmup = {'type': 'LinearLR', 'epochs': 'warmup', 'start_factor': start_factor}
        _cosine_annealing = {'type': 'CosineAnnealingLR', 'eta_min': eta_min}

        # LR schedule: list of phase dicts, combined via SequentialLR.
        # Phase 'epochs': 'warmup' | int | float in (0,1) | omitted (= rest).
        self.lr_schedule = [
            [_warmup, _cosine_annealing],                                                           # 0: Warmup + Cosine (default)
            [_warmup, {'type': 'ConstantLR', 'epochs': 0.8, 'factor': 1.0}, _cosine_annealing],     # 1: Warmup + Stable + Decrease, s=0.8)
            [_warmup, {'type': 'LinearLR', 'start_factor': 1.0, 'eta_min': eta_min}],               # 2: Warmup + Linear Anneal
            [_warmup, {'type': 'CosineAnnealingWarmRestarts', 'n_cycles': 3, 'eta_min': eta_min}],  # 3: Warmup + Cosine Restarts
            [_warmup, {'type': 'PolynomialLR', 'power': 2.0, 'eta_min': eta_min}],                  # 4: Warmup + Polynomial (p=2)
        ][0]

        self.refined_last_epochs = 0
        self.refine_last_dict_scales = {'bce': 0.2, 'iou': 2.0, 'ot': 0, 'ssim': 0.5}
