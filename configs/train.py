import math


class ConfigTrain:
    def __init__(self, base) -> None:
        # Learning rate settings
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)
        self.lr_decay_epochs = [1e5]
        self.lr_decay_rate = 0.5

        # Optimizer settings
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]

        # Epoch settings
        self.epoch_st = 1

        # Fine-tuning strategy for last few epochs
        self.more_refined_training_epoch = 0
        self.ft_dict_scales = {'bce': 0.0, 'iou': 1.0, 'ot': 1.0, 'ssim': 1.0}
