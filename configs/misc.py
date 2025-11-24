import os


class ConfigMisc:
    def __init__(self, base) -> None:
        # Callbacks - inactive
        self.verbose_eval = True
        self.only_S_MAE = False

        # others
        self.device = [0, 'cpu'][0]     # .to(0) == .to('cuda:0')

        self.batch_size_valid = 1
        self.rand_seed = 7
        run_sh_file = os.path.join('scripts', 'train.sh')
        if not os.path.isfile(run_sh_file):
            raise FileNotFoundError(
                f"Expected train script not found: {run_sh_file}. "
                "Please create it or adjust the path in configs/misc.py."
            )
        with open(run_sh_file, 'r') as f:
            lines = f.readlines()
            self.save_last = int([l.strip() for l in lines if "'{}')".format(base.task) in l and 'save_last=' in l][0].split('save_last=')[-1].split()[0])
            self.save_step = int([l.strip() for l in lines if "'{}')".format(base.task) in l and 'save_step=' in l][0].split('save_step=')[-1].split()[0])
