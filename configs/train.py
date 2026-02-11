import math


class ConfigTrain:
    def __init__(self, base) -> None:
        # Learning rate settings
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)

        # Optimizer settings
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]

        # Epoch settings
        self.epoch_st = 1

        # Fine-tuning strategy for last few epochs
        self.refined_last_epochs = 0
        self.refine_last_dict_scales = {'bce': 0, 'iou': 1.0, 'ot': 0, 'ssim': 0}
