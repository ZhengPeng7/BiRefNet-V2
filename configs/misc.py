import os


class ConfigMisc:
    def __init__(self, base) -> None:
        self.verbose_eval = True
        # Eval-only glibc malloc tuning: keep freed ~100MB float64 temporaries in the process heap
        # instead of returning them to the kernel (metric kernels churn many per large image).
        # ~1.9x faster, byte-identical metrics; costs held RSS (~12GB @ 8 workers). False = stock glibc.
        self.eval_malloc_tuning = True
        # Dev tool: wrap Trainer with PerformanceProfiler (utils/logger.py). Off by default
        # (byte-identical); enable via scripts/profile_train.sh which sets PROFILE_TRAINING=1.
        self.profile_training = os.environ.get('PROFILE_TRAINING', '0') == '1'
        self.device = [0, 'cpu'][0]     # .to(0) == .to('cuda:0')
        self.batch_size_valid = 1
        self.rand_seed = 7

        # Anchor to the package root so `import configs.config` works from any CWD;
        # experiment copies are full trees, so each copy resolves its own scripts/train.sh.
        run_sh_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'train.sh')
        if not os.path.isfile(run_sh_file):
            raise FileNotFoundError(
                f"Expected train script not found: {run_sh_file}. "
                "Please create it or adjust the path in configs/misc.py."
            )
        with open(run_sh_file, 'r') as f:
            lines = f.readlines()
        task_lines = [l.strip() for l in lines if f"'{base.task}')" in l]

        def _parse_field(field: str) -> int:
            line = next((l for l in task_lines if f'{field}=' in l), None)
            if line is None:
                raise ValueError(
                    f"Task '{base.task}': field '{field}' not found in {run_sh_file}. "
                    f"Add a case branch (or the missing field) for this task in scripts/train.sh."
                )
            return int(line.split(f'{field}=')[-1].split()[0])

        self.save_last = _parse_field('save_last')
        self.save_step = _parse_field('save_step')
