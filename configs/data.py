


class ConfigData:
    def __init__(self, base) -> None:
        # Data settings
        self.size = (1024, 1024) if base.task not in ['General-2K'] else (2560, 1440)   # wid, hei. Can be overwritten by dynamic_size in training.
        self.num_workers = min(base.batch_size, 8)
        self.dynamic_size = [None, ((512-256, 2048+256), (512-256, 2048+256))][0]       # wid, hei. It might cause errors in using compile.
        self.background_color_synthesis = False                                         # whether to use pure bg color to replace the original backgrounds.
        self.preproc_methods = ['flip', 'enhance', 'rotate', 'pepper', 'crop'][:0 if not self.background_color_synthesis else 1]
        self.data_aug_bg_replace_prob = 0.1

        self.load_all = False and self.dynamic_size is None     # Turn it on/off by your case. It may consume a lot of CPU memory. And for multi-GPU (N), it would cost N times the CPU memory to load the data.
                                                                #   Machines with > 70GB CPU memory can run the whole training on DIS5K with default setting.
                                                                # 2. Higher PyTorch version may fix it: https://github.com/pytorch/pytorch/issues/119607.
                                                                # 3. But compile in 2.0.1 < Pytorch < 2.5.0 seems to bring no acceleration for training.
        self.load_all_with_parallel = True and self.load_all    # Whether to use parallel loading when load_all is True. It requires `pip install joblib`.
