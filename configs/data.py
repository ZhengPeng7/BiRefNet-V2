class ConfigData:
    def __init__(self, base) -> None:
        self.size = (1024, 1024) if base.task not in ['General-2K'] else (2560, 1440)
        self.num_workers = min(base.batch_size, 8)
        self.dynamic_size = [None, ((256, 2304), (256, 2304))][0]
        self.background_color_synthesis = False
        self.preproc_methods = ['flip', 'jitter', 'crop', 'rotate'][:1] if not self.background_color_synthesis else ['flip']
        self.jitter_params = {'brightness': 0.3, 'contrast': 0.3, 'saturation': 0.3, 'hue': 0.1}
        self.data_aug_bg_replace_prob = 0.1

        self.load_all = False
        self.load_all_with_parallel = self.load_all
