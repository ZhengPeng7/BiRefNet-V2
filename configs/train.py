import math


class ConfigTrain:
    def __init__(self, base) -> None:
        # TRAINING settings
        self.lr = 3e-4 * math.sqrt(base.batch_size / 4)                             # DIS needs high lr to converge faster. Adapt the lr linearly
        self.optimizer = ['AdamW', 'Lion', 'Muon'][1]
        self.more_refined_training_epoch = 0                                        # The last epochs to adapt losses for more refined training.
        self.ft_dict_scales = {'bce': 0.0, 'iou': 1.0, 'ot': 1.0, 'ssim': 1.0}      # Scales to reduce certain losses for more refined training.

        # TRAINING settings - inactive
        self.epoch_st = 1
        self.lr_decay_epochs = [1e5]    # Set to negative N to decay the lr in the last N-th epoch.
        self.lr_decay_rate = 0.5
        # Loss
        if base.task not in ['Matting']:
            self.lambdas_pix_last = {
                # Keep all losses at the same quantity scale.
                'bce': 30 * 1,          # high performance
                'iou': 1.5 * 1,         # 0 / 255
                'ssim': 200 * 1,          # help contours,
                'ot': 100 * 1,  # boundary loss with optimal transport.

                'iou_patch': 0.5 * 0,   # 0 / 255, win_size = (64, 64)
                'mae': 30 * 0,
                'mse': 30 * 0,         # can smooth the saliency map
                'reg': 100 * 0,
                'cnt': 5 * 0,          # help contours
                'structure': 5 * 0,    # structure loss from codes of MVANet. A little improvement on DIS-TE[1,2,3], a bit more decrease on DIS-TE4.
            }
        else:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'ssim': 10 * 1,
                'iou': 0.5 * 0, 'iou_patch': 0.5 * 0, 'mae': 100 * 1, 'mse': 30 * 0, 'reg': 100 * 0, 'cnt': 5 * 0, 'structure': 5 * 0,
            }
        self.lambdas_cls = {
            'ce': 5.0
        }
