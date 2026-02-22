import math


class ConfigTrain:
    def __init__(self, base) -> None:
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]
        self.epoch_st = 1
        self.grad_clip_norm = 1.0
        self.refined_last_epochs = 0
        self.refine_last_dict_scales = {'bce': 0.2, 'iou': 2.0, 'ot': 0, 'ssim': 0.5}
