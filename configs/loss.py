class ConfigLoss:
    def __init__(self, base) -> None:
        # OR loss lives in its strategy config (e.g. config.or_gradient['loss'], configs/model.py).

        # Pixel-level loss weights.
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
