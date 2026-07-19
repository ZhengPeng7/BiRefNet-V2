import os
import json
import argparse
from glob import glob
import prettytable as pt

from metrics import evaluator, sort_scores
from utils.data import PRED_VALID_EXTENSIONS
from configs.config import config


def _load_existing_rows(log_path, field_names):
    """Parse existing PrettyTable log to recover previously stored rows (keyed by method name)."""
    existing = {}
    if not os.path.exists(log_path):
        return existing
    try:
        n = len(field_names)
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line.startswith('&'):
                    continue
                parts = [p.strip() for p in line.split('&') if p.strip()]
                if len(parts) != n:
                    continue
                if parts[0] == 'Dataset' and parts[1] == 'Method':
                    # Validate schema: header must match expected field_names
                    if parts != field_names:
                        return {}
                    continue
                existing[parts[1]] = parts  # key by Method name
    except Exception:
        pass
    return existing


def _sort_key(model_name):
    for separator in ('--epoch_', 'epoch_'):
        parts = model_name.split(separator)
        if len(parts) == 2:
            method_name = parts[0].rstrip('-_')
            try:
                epoch_num = int(parts[1].split('-')[0])
            except ValueError:
                epoch_num = 0
            return (method_name, -epoch_num)
    return (model_name, 0)


def _build_and_save_table(log_path, field_names, all_rows):
    """Rebuild table from all_rows, overwrite log file. Returns table for printing.

    Cells are stripped before insertion so the written table is identical whether a row
    came fresh from _fmt_score (which pads, e.g. HCE '719 ') or was parsed back from an
    existing log (stripped): parse -> rewrite is lossless and resume never shifts widths."""
    tb = pt.PrettyTable()
    tb.vertical_char = '&'
    tb.field_names = field_names
    tb.min_width["Method"] = max(max((len(m) for m in all_rows.keys()), default=40), 40)
    for model_name in sorted(all_rows.keys(), key=_sort_key):
        tb.add_row([c.strip() if isinstance(c, str) else c for c in all_rows[model_name]])
    with open(log_path, 'w') as f:
        f.write(str(tb) + '\n')
    return tb


# Transient per-lane shard row tables; --merge folds them into the canonical log then deletes them.
PARTS_DIR = '.eval_parts'

TASK_TO_FIELD_NAMES = {
    'DIS5K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
    'COD': ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", 'MAE', "maxFm", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
    'HRSOD': ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MAE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
    'General': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
    'Matting': ["Dataset", "Method", "SAD", "MSE", "MAD", "SAD-T", "MSE-T", "MAD-T", "GRAD", "CONN",
                "Smeasure", "maxFm", "meanFm", "adpFm"],
    'General-2K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
    'PolypSeg': ["Dataset", "Method", "meanDice", "meanIoU", "wFmeasure", "Smeasure", "maxEm", 'MAE', "maxFm", "meanFm", "meanEm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
    'Others': ["Dataset", "Method", "Smeasure", 'MAE', "maxEm", "meanEm", "maxFm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
}


def do_eval(args):
    os.makedirs(args.save_dir, exist_ok=True)
    for data_name in args.data_lst.split('+'):
        print('#' * 20, data_name, '#' * 20)
        # Skip the testset only if NO method has predictions for it (checking just
        # model_lst[0] silently skipped every other method on heterogeneous e_preds).
        if not any(glob(os.path.join(args.pred_root, m, data_name)) for m in args.model_lst):
            print(f'Skip dataset {data_name}.')
            continue
        gt_paths = sorted(glob(os.path.join(args.gt_root, data_name, 'gt', '*')))

        field_names = TASK_TO_FIELD_NAMES.get(config.task, TASK_TO_FIELD_NAMES['Others'])
        log_path = os.path.join(args.save_dir, f'{data_name}_eval.log')

        # Load previously stored rows from existing log file
        all_rows = _load_existing_rows(log_path, field_names)  # method_name -> row_list
        if args.shard:
            # Lane mode: this process owns a disjoint model shard. Rows go to a transient
            # lossless JSON part; the canonical log is written only by the single-process
            # --merge after the stage barrier, so N concurrent lanes never share a mutable file.
            os.makedirs(PARTS_DIR, exist_ok=True)
            part_path = os.path.join(PARTS_DIR, f'{data_name}_{args.shard_k}.part')
            own_rows = {}
            if os.path.exists(part_path):
                with open(part_path) as f:
                    own_rows = json.load(f)
            skip_rows = {**all_rows, **own_rows}  # resume: canonical + own unfinished part
            all_rows, out_path = own_rows, part_path
        else:
            skip_rows, out_path = all_rows, log_path

        tb = None
        for model_name in args.model_lst:
            pred_paths = [p.replace(args.gt_root, os.path.join(args.pred_root, model_name)).replace('/gt/', '/') for p in gt_paths]

            # Skip already-evaluated methods (match by exact method name from log).
            # Safe because inference is deterministic: same method name → same ckpt → identical preds.
            # Escape hatch: --force re-evaluates all; or delete the log file for a fresh start.
            if not args.force and model_name in skip_rows:
                print(f'\tSkipping model (already evaluated): {model_name}')
                continue

            # Per-model skip: this method has no prediction dir for this testset at all.
            if not glob(os.path.join(args.pred_root, model_name, data_name)):
                print(f'\tSkipping model (no {data_name} predictions): {model_name}')
                continue

            print(f'\tEvaluating model: {model_name}...')

            n_pred = sum(1 for p in pred_paths if any(os.path.exists(p[:-4] + e) for e in PRED_VALID_EXTENSIONS))
            if n_pred < len(gt_paths):
                print(f'\t[WARN] {model_name}/{data_name}: only {n_pred}/{len(gt_paths)} predictions present — '
                      f'score is over a SUBSET and NOT comparable to full-coverage methods.')

            results = evaluator(
                gt_paths=gt_paths,
                pred_paths=pred_paths,
                metrics=args.metrics.split('+'),
                verbose=config.verbose_eval,
                num_workers=args.num_workers,
            )
            scores = sort_scores(config.task, results)
            def _fmt_score(s):
                if s >= 1:  # >= so a perfect 1.0 renders as '1.0 ', not '.000'
                    return format(s, '<4')
                if s < 0.01 and s >= 0:
                    return '.' + format(s, '.5f').split('.')[-1]
                return '.' + format(s, '.3f').split('.')[-1]
            scores = [_fmt_score(s) for s in scores]
            all_rows[model_name] = [data_name, model_name] + scores

            # Incremental save after each model so a Ctrl-C doesn't lose completed results.
            if args.shard:
                with open(out_path, 'w') as f:
                    json.dump(all_rows, f, indent=1)
            else:
                tb = _build_and_save_table(out_path, field_names, all_rows)

        if tb is not None:
            print(tb)


def do_merge(args):
    """Fold all transient shard part-tables into the canonical {testset}_eval.log.

    Run once per testset stage after every lane finished (the barrier). The table is
    rebuilt sorted by _sort_key, so the merged log is byte-deterministic regardless of
    lane count or completion order. Parts are deleted on success."""
    os.makedirs(args.save_dir, exist_ok=True)
    field_names = TASK_TO_FIELD_NAMES.get(config.task, TASK_TO_FIELD_NAMES['Others'])
    for data_name in args.data_lst.split('+'):
        log_path = os.path.join(args.save_dir, f'{data_name}_eval.log')
        merged = _load_existing_rows(log_path, field_names)
        part_paths = sorted(glob(os.path.join(PARTS_DIR, f'{data_name}_*.part')))
        for part_path in part_paths:
            with open(part_path) as f:
                merged.update(json.load(f))
        if not merged:
            print(f'[merge] {data_name}: no rows to merge.')
            continue
        print(_build_and_save_table(log_path, field_names, merged))
        for part_path in part_paths:
            os.remove(part_path)
        print(f'[merge] {data_name}: folded {len(part_paths)} part(s) into {log_path} ({len(merged)} rows).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_root', type=str, help='ground-truth root', default=os.path.join(config.data_root_dir, config.task))
    parser.add_argument('--pred_root', type=str, help='prediction root', default='./e_preds')
    parser.add_argument('--data_lst', type=str, help='test datasets', default=config.testsets.replace(',', '+'))
    parser.add_argument('--save_dir', type=str, help='directory to save results', default='e_results')
    parser.add_argument('--metrics', type=str, help='candidate competitors', default='+'.join(['S', 'MAE']))
    parser.add_argument('--ckpt_folder', type=str, default=None, help='Only evaluate methods from this ckpt folder (matches inference.py --ckpt_folder)')
    parser.add_argument('--force', action='store_true', help='Re-evaluate all methods, even if already in log file (default: skip methods whose method name is already in the log)')
    parser.add_argument('--num_workers', type=int, default=8, help='process-pool size for per-image metric computation')
    parser.add_argument('--shard', type=str, default='', help="'K/N': evaluate only the K-th of N disjoint model shards; rows go to .eval_parts/ (lane mode; console meant to be redirected to e_logs/)")
    parser.add_argument('--merge', action='store_true', help='fold .eval_parts/ shard rows into the canonical log (run once after all lanes of the stage finished)')
    args = parser.parse_args()

    if args.metrics == 'all':
        all_metrics = ['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'Dice', 'IoU',
                       'SAD', 'MAD', 'SAD_T', 'MSE_T', 'MAD_T', 'GRAD', 'CONN']
        has_dis = any('DIS-' in d for d in args.data_lst.split('+'))
        if has_dis:
            all_metrics.append('HCE')
        if config.task == 'Matting':
            all_metrics[all_metrics.index('MSE')] = 'mMSE'
        args.metrics = '+'.join(all_metrics)

    if args.merge:
        # Merge mode touches only the part/canonical tables; no model discovery needed.
        do_merge(args)
        exit(0)

    try:
        all_methods = sorted(
            [m for m in os.listdir(args.pred_root) if 'epoch_' in m],
            key=_sort_key
        )
    except Exception as e:
        print(f"Exception: {type(e).__name__} at line {e.__traceback__.tb_lineno} of {__file__}: {e}")
        all_methods = sorted(os.listdir(args.pred_root))

    if args.ckpt_folder and args.ckpt_folder.lower() != 'all':
        # Derive expected method names using the same logic as inference.py
        ckpt_files = sorted(glob(os.path.join(args.ckpt_folder, '*.pth')))
        expected_prefixes = set()
        for w in ckpt_files:
            parts = w.split(os.sep)[-2:]
            method = '--'.join(p.removesuffix('.pth') for p in parts)
            expected_prefixes.add(method)
        args.model_lst = [m for m in all_methods if any(m == ep or m.startswith(ep + '-') for ep in expected_prefixes)]
        if not args.model_lst:
            print(f'Warning: no matching predictions found in {args.pred_root} for ckpt_folder {args.ckpt_folder}')
            print(f'  Expected methods: {sorted(expected_prefixes)}')
            print(f'  Available methods: {all_methods}')
            exit(1)
    else:
        args.model_lst = all_methods

    if args.shard:
        shard_k, shard_n = map(int, args.shard.split('/'))
        assert 1 <= shard_k <= shard_n, f'bad --shard {args.shard!r}, expected K/N with 1<=K<=N'
        args.shard_k = shard_k
        args.model_lst = args.model_lst[shard_k - 1::shard_n]  # deterministic round-robin split
        print(f'[shard {shard_k}/{shard_n}] {len(args.model_lst)} model(s): {args.model_lst}')

    do_eval(args)
