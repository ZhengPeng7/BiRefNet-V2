class ConfigData:
    def __init__(self, base) -> None:
        self.size = (1024, 1024) if base.task not in ['General-2K'] else (2560, 1440)
        # Decoupled resolutions:
        # - size:    backbone input (heavy global path)
        # - ir_size: InwardReference / decoder spatial pyramid / final pred resolution
        # - or_size: OutwardReference supervision resolution
        # Default ir_size == or_size == size → byte-equivalent to original.
        self.ir_size = self.size
        self.or_size = self.ir_size
        self.max_size = (max(self.size[0], self.ir_size[0], self.or_size[0]),
                         max(self.size[1], self.ir_size[1], self.or_size[1]))
        for _name, _val in (('size', self.size), ('ir_size', self.ir_size), ('or_size', self.or_size)):
            assert _val[0] % 32 == 0 and _val[1] % 32 == 0, f"{_name}={_val} must be divisible by 32"
        self.num_workers = min(base.batch_size, 8)
        self.dynamic_size = [None, ((256, 2304), (256, 2304))][0]
        self.background_color_synthesis = False
        self.preproc_methods = ['flip', 'jitter', 'crop', 'rotate'][:1] if not self.background_color_synthesis else ['flip']
        self.jitter_params = {'brightness': 0.3, 'contrast': 0.3, 'saturation': 0.3, 'hue': 0.1}
        self.data_aug_bg_replace_prob = 0.1

        self.load_all = False
        self.load_all_with_parallel = self.load_all
