import os
import argparse

from .data import ConfigData
from .model import ConfigModel
from .task import ConfigTask
from .train import ConfigTrain
from .misc import ConfigMisc


class Config:
    def __init__(self) -> None:
        # Main active settings
        self.batch_size = 4                                     # Multi-GPU+BF16 training for 76GB / 62GB, without/with compile, on each A100.
        self.mixed_precision = ['no', 'fp16', 'bf16', 'fp8'][2] # 2. FP8 doesn't show acceleration in the torch.compile mode.
        # Faster-Training settings
        self.compile = True                                     # 1. PyTorch<=2.0.1 has an inherent CPU memory leak problem; 2.0.1<PyTorch<2.5.0 cannot successfully compile.
        self.precisionHigh = True
        self.SDPA_enabled = True                                # H200x1 + compile==True.  None: 43GB + 14s, math: 43GB + 15s, mem_eff: 35GB + 15s.
                                                                # H200x1 + compile==False. None: 54GB + 25s, math: 51GB + 26s, mem_eff: 40GB + 25s.

        # PATH settings
        # Make up your file system as: SYS_HOME_DIR/codes/dis/BiRefNetv2, SYS_HOME_DIR/datasets/dis/xx, SYS_HOME_DIR/weights/xx
        self.sys_home_dir = [os.path.expanduser('~'), '/mnt/shared-storage-user/ma4agi-gpu/zhengpeng'][1]   # Default, custom
        self.data_root_dir = os.path.join(self.sys_home_dir, 'mounts/single-cell/zhengpeng/datasets/dis')

        # Import sub-configs
        for sub_cfg_cls in (ConfigTask, ConfigData, ConfigModel, ConfigTrain, ConfigMisc):
            sub_cfg = sub_cfg_cls(self)      # 把当前 Config 传进去
            for k, v in sub_cfg.__dict__.items():
                setattr(self, k, v)


# Initialize the global config.
config = Config()


# Return task for choosing settings in shell scripts.
def main():
    parser = argparse.ArgumentParser(description='Only choose one argument to activate.')
    parser.add_argument('--print_task', action='store_true', help='print task name')
    parser.add_argument('--print_testsets', action='store_true', help='print validation set')
    args = parser.parse_args()

    config = Config()
    for arg_name, arg_value in args._get_kwargs():
        if arg_value:
            print(config.__getattribute__(arg_name[len('print_'):]))


if __name__ == '__main__':
    main()
