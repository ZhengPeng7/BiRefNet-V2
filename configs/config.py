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
