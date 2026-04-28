"""Select the best checkpoint(s) by mean metric across all task testsets.

Reads <e_results_dir>/<testset>_eval.log produced by `train_test.sh`,
aggregates the chosen metric across all testsets per (method-epoch[-reso])
identifier, and writes the rows of the best method(s) (ties included)
to <e_results_dir>/<task>.log preserving the PrettyTable format.

Default per-task metric:
  Matting → SAD (lower better)
  others  → maxFm (higher better)
"""
import argparse
import os
import sys
from pathlib import Path

# Allow `from configs.config import config` when invoked from anywhere.
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))

# Per-task field column ordering — kept in sync with eval.py:65-73.
TASK_TO_FIELDS = {
    'DIS5K':      ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
    'COD':        ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", "MAE", "maxFm", "adpEm", "adpFm", "HCE", "mBA", "maxBIoU", "meanBIoU"],
    'HRSOD':      ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", "MAE", "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", "mBA", "maxBIoU", "meanBIoU"],
    'General':    ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
    'Matting':    ["Dataset", "Method", "SAD", "MSE", "MAD", "SAD-T", "MSE-T", "MAD-T", "GRAD", "CONN", "Smeasure", "maxFm", "meanFm", "adpFm"],
    'General-2K': ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
    'PolypSeg':   ["Dataset", "Method", "meanDice", "meanIoU", "wFmeasure", "Smeasure", "maxEm", "MAE", "maxFm", "meanFm", "meanEm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
}

# Per-task testset list — kept in sync with configs/task.py.
TASK_TO_TESTSETS = {
    'DIS5K':      ['DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4'],
    'COD':        ['CHAMELEON', 'NC4K', 'TE-CAMO', 'TE-COD10K'],
    'HRSOD':      ['DAVIS-S', 'TE-HRSOD', 'TE-UHRSD', 'DUT-OMRON', 'TE-DUTS'],
    'General':    ['DIS-VD', 'TE-P3M-500-NP'],
    'General-2K': ['DIS-VD', 'TE-P3M-500-NP'],
    'Matting':    ['TE-P3M-500-P', 'TE-P3M-500-NP'],
    'PolypSeg':   ['TE-Kvasir', 'TE-CVC-ClinicDB', 'TE-CVC-ColonDB', 'TE-CVC-300', 'TE-ETIS'],
}

# Per-task default ranking metric.
TASK_TO_DEFAULT_METRIC = {t: 'maxFm' for t in TASK_TO_FIELDS}
TASK_TO_DEFAULT_METRIC['Matting'] = 'SAD'

HIGH_BETTER = {'maxFm', 'wFmeasure', 'Smeasure', 'meanEm', 'maxEm', 'meanFm',
               'adpEm', 'adpFm', 'mBA', 'maxBIoU', 'meanBIoU', 'meanDice', 'meanIoU'}
LOW_BETTER  = {'MAE', 'HCE', 'MSE', 'SAD', 'MAD', 'SAD-T', 'MSE-T', 'MAD-T', 'GRAD', 'CONN'}

TIE_TOL = 1e-6


def parse_eval_log(log_path, fields):
    """Parse a PrettyTable-format eval log → (header_lines, list of {method_id, raw_line, metrics})."""
    if not log_path.exists():
        raise FileNotFoundError(f"Eval log not found: {log_path}")
    header_lines = []
    rows = []
    with open(log_path) as f:
        lines = f.readlines()
    # First 3 non-empty lines are the PrettyTable header (+---+, & header &, +---+).
    for line in lines[:3]:
        header_lines.append(line)
    for line in lines:
        s = line.rstrip('\n')
        if not s.startswith('&'):
            continue
        cells = [c.strip() for c in s.split('&')[1:-1]]
        if len(cells) != len(fields):
            continue
        if cells[0] == 'Dataset':  # column header row
            continue
        method_id = cells[1]
        metrics = {}
        for i, fname in enumerate(fields[2:], start=2):
            try:
                metrics[fname] = float(cells[i])
            except ValueError:
                metrics[fname] = float('nan')
        rows.append({'method_id': method_id, 'raw_line': s, 'metrics': metrics})
    return header_lines, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])

    # Default task: try config; fall back to 'DIS5K' if config import fails (e.g. CWD without scripts/train.sh).
    try:
        from configs.config import config as _cfg
        _default_task = _cfg.task
    except Exception:
        _default_task = 'DIS5K'

    parser.add_argument('--task', type=str, default=_default_task,
                        choices=list(TASK_TO_FIELDS.keys()),
                        help=f'Task name (default: {_default_task})')
    parser.add_argument('--metric', type=str, default=None,
                        help='Metric to optimize (default: per-task — Matting=SAD, others=maxFm)')
    parser.add_argument('--e_results_dir', type=str, default='e_results',
                        help='Directory containing <testset>_eval.log files (default: ./e_results)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite the output <task>.log instead of appending (default: append).')
    args = parser.parse_args()

    fields = TASK_TO_FIELDS[args.task]
    metric = args.metric or TASK_TO_DEFAULT_METRIC[args.task]
    if metric not in fields[2:]:
        parser.error(f"Metric {metric!r} not in {args.task} fields {fields[2:]}")
    if metric in HIGH_BETTER:
        direction = 'higher'
    elif metric in LOW_BETTER:
        direction = 'lower'
    else:
        parser.error(f"Metric {metric!r} direction unknown — extend HIGH_BETTER/LOW_BETTER.")

    testsets = TASK_TO_TESTSETS[args.task]
    e_dir = Path(args.e_results_dir).resolve()

    per_ts_rows = {}
    header_lines = None
    for ts in testsets:
        hdr, rows = parse_eval_log(e_dir / f'{ts}_eval.log', fields)
        per_ts_rows[ts] = rows
        if header_lines is None:
            header_lines = hdr

    # Sanity: detect placeholder column (chosen metric is .000 everywhere → not computed for this task).
    all_vals = [r['metrics'][metric] for ts in testsets for r in per_ts_rows[ts]]
    if all_vals and all((v != v) or abs(v) < 1e-9 for v in all_vals):
        raise SystemExit(
            f"Metric {metric!r} appears to be a placeholder (all zero/NaN) in task {args.task} eval logs. "
            f"Likely it was not computed by `eval.py`. Pick a different --metric."
        )

    # Collect method ids that appear in *every* testset.
    sets_per_ts = [set(r['method_id'] for r in per_ts_rows[ts]) for ts in testsets]
    full_coverage = set.intersection(*sets_per_ts) if sets_per_ts else set()
    skipped = set.union(*sets_per_ts) - full_coverage if sets_per_ts else set()

    method_means = {}
    for mid in sorted(full_coverage):
        per_ts_metric = []
        for ts in testsets:
            row = next(r for r in per_ts_rows[ts] if r['method_id'] == mid)
            v = row['metrics'][metric]
            if v != v:  # NaN
                raise SystemExit(
                    f"Method {mid!r} has NaN for metric {metric!r} in testset {ts!r}. "
                    f"Eval pipeline did not produce this value — fix eval logs or pick a different metric."
                )
            per_ts_metric.append(v)
        method_means[mid] = sum(per_ts_metric) / len(per_ts_metric)

    if not method_means:
        raise SystemExit("No method has rows in every testset; cannot rank.")

    best_value = max(method_means.values()) if direction == 'higher' else min(method_means.values())
    best_methods = [mid for mid, mv in method_means.items() if abs(mv - best_value) <= TIE_TOL]
    best_methods.sort()

    out_path = e_dir / f'{args.task}.log'
    mode = 'w' if args.overwrite else 'a'
    needs_separator = (mode == 'a' and out_path.exists() and out_path.stat().st_size > 0)
    with open(out_path, mode) as f:
        if needs_separator:
            f.write('\n')
        f.write(f"# select_best_ckpt: metric={metric} ({direction}-better), best mean={best_value:.6f}, "
                f"n_methods_ranked={len(method_means)}\n")
        f.writelines(header_lines)
        for mid in best_methods:
            for ts in testsets:
                row = next(r for r in per_ts_rows[ts] if r['method_id'] == mid)
                f.write(row['raw_line'] + '\n')
        f.write(header_lines[-1])  # closing border (matches the 1st/3rd top line)

    # Summary
    print(f"Task:              {args.task}")
    print(f"Metric:            {metric} ({direction}-better)")
    print(f"Testsets ({len(testsets)}):       {testsets}")
    print(f"Methods ranked:    {len(method_means)} (full coverage)")
    if skipped:
        print(f"Skipped (partial): {len(skipped)} method(s) without rows in every testset")
    print(f"Best mean {metric}: {best_value:.6f}")
    print(f"Best method(s) ({len(best_methods)}):")
    for mid in best_methods:
        print(f"  - {mid}")
    print(f"Wrote: {out_path}")


if __name__ == '__main__':
    main()
