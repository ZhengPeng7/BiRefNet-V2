import os


class ConfigMisc:
    def __init__(self, base) -> None:
        self.verbose_eval = True
        # Eval-only glibc malloc tuning: keep freed large (~100MB) float64 temporaries in
        # the process heap instead of munmap-ing them back to the kernel each time. The
        # metric kernels churn many such arrays per large image; stock glibc pays a
        # page-fault + zero-fill storm (amplified across worker processes). Reusing the
        # heap blocks is ~1.9x faster with byte-identical metric values. Trade-off: peak
        # RSS is held for the eval process lifetime (~12GB at 8 workers on DIS5K). Set to
        # False to restore stock glibc allocation behavior (byte-identical, just slower).
        self.eval_malloc_tuning = True
        self.device = [0, 'cpu'][0]     # .to(0) == .to('cuda:0')
        self.batch_size_valid = 1
        self.rand_seed = 7

        # Anchor to the package root so importing configs works from any CWD
        # (a bare relative path broke `import configs.config` outside the repo root
        # and forced per-tool chdir/try-except workarounds). Experiment copies are
        # full trees, so each copy still resolves its own scripts/train.sh.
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
