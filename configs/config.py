import argparse
import os

from .data import ConfigData
from .loss import ConfigLoss
from .misc import ConfigMisc
from .model import ConfigModel
from .task import ConfigTask
from .train import ConfigTrain


class Config:
    def __init__(self) -> None:
        self.global_batch_size = 8
        self.batch_size = 4       # per-GPU, adjusted at runtime by train.py based on num_gpus
        self.mixed_precision = ['no', 'fp16', 'bf16', 'fp8'][2]
        self.compile = True
        # inference.py only. Compiled preds are not byte-identical to eager (~.001 metric drift)
        # -> keep off for evals; auto-off at variable resolution (--resolution None).
        self.compile_inference = False
        self.precisionHigh = True

        # Project-level path settings (auto-detect platform by file path)
        platform = 'runpod' if os.path.abspath(__file__).startswith('/workspace') else 'H'
        platform_index = ['runpod', 'H'].index(platform)
        self.sys_home_dir = [
            '/workspace',
            '/mnt/shared-storage-gpfs2/single-cell/zhengpeng'
        ][platform_index]
        self.data_root_dir = os.path.join(self.sys_home_dir, 'datasets/others/dis')

        for sub_cfg_cls in (ConfigTask, ConfigData, ConfigModel, ConfigTrain, ConfigLoss, ConfigMisc):
            sub_cfg = sub_cfg_cls(self)
            for k, v in sub_cfg.__dict__.items():
                setattr(self, k, v)

        # Decoupled-size compatibility: only pyramid_neck backbones (DINOv3 / ViT)
        # support driving the decoder at a resolution independent of the backbone.
        if self.ir_size != self.size or self.or_size != self.size:
            bb_name = self.bb if isinstance(self.bb, str) else ''
            if not ('dino' in bb_name or 'vit' in bb_name):
                raise ValueError(
                    f"ir_size/or_size decoupling requires a pyramid_neck backbone "
                    f"(DINOv3 / ViT), got bb={bb_name!r}."
                )

        if self.compile and self.dynamic_size is not None:
            raise ValueError(
                "compile=True is incompatible with dynamic_size != None "
                "(varying input shapes break the torch.compile graph). "
                "Set compile=False to use dynamic_size."
            )


config = Config()


def main():
    parser = argparse.ArgumentParser(description='Only choose one argument to activate.')
    parser.add_argument('--print_task', action='store_true', help='print task name')
    parser.add_argument('--print_testsets', action='store_true', help='print validation set')
    args = parser.parse_args()

    for arg_name, arg_value in vars(args).items():
        if arg_value:
            print(getattr(config, arg_name.removeprefix('print_')))


if __name__ == '__main__':
    main()
