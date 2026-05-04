#!/usr/bin/env python3
"""Compute paper-style dataset-level metrics for each (method, testset).

Why this exists separately from build_per_sample_metrics.py:
  Per-sample tables store one scalar per image (e.g. each image's max-of-curve
  for maxFm). Paper-style dataset metrics for maxFm / maxEm aggregate
  differently — they take the MAX over thresholds of the MEAN F-curve / E-curve
  across images. So you cannot simply average the per-sample csv values to get
  the same number that appears in SOTA tables.

  This tool calls BiRefNet2's `evaluator()` once per (method, testset) to
  produce the correct paper-style scalars and writes a flat csv.

Output csv columns:
  task, method, testset, Sm, MAE, MSE, wFm, maxFm, meanFm, adpFm, maxEm, meanEm, adpEm

Default output path: BiRefNet2/tools/vis_res/dataset_summary.csv
(Existing rows are merged: a method×testset already in the file is overwritten.)
"""
import argparse
import csv
import os
import sys
from glob import glob
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / 'BiRefNet2'))
from metrics import evaluator  # noqa: E402

FIELDS = ['task', 'method', 'testset',
          'Sm', 'MAE', 'MSE', 'wFm',
          'maxFm', 'meanFm', 'adpFm',
          'maxEm', 'meanEm', 'adpEm']

# All metrics that evaluator() needs to populate every column above.
EVAL_METRICS = ['S', 'MAE', 'MSE', 'WF', 'F', 'E']


def _row_key(task, method, testset):
    return (task, method, testset)


def _load_existing(out_path):
    if not os.path.exists(out_path):
        return {}, FIELDS
    with open(out_path) as f:
        reader = csv.DictReader(f)
        rows = {_row_key(r['task'], r['method'], r['testset']): r for r in reader}
        fields = reader.fieldnames or FIELDS
    return rows, fields


def _write_atomic(out_path, fields, rows_dict):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in sorted(rows_dict.keys()):
            w.writerow(rows_dict[k])
    os.replace(tmp, out_path)


def _format(v):
    if v is None:
        return ''
    return f'{v:.6f}'


def compute_one(task, method, testset, pred_root, gt_root, num_workers):
    gt_dir = os.path.join(gt_root, task, testset, 'gt')
    pred_dir = os.path.join(pred_root, task, method, testset)
    gt_paths = sorted(glob(os.path.join(gt_dir, '*')))
    if not gt_paths:
        print(f'  ✗ no GT under {gt_dir}', file=sys.stderr)
        return None
    pred_paths = []
    for g in gt_paths:
        stem = os.path.splitext(os.path.basename(g))[0]
        pp = os.path.join(pred_dir, stem + '.png')
        pred_paths.append(pp)
    results = evaluator(gt_paths=gt_paths, pred_paths=pred_paths,
                        metrics=EVAL_METRICS, num_workers=num_workers)

    return {
        'task': task, 'method': method, 'testset': testset,
        'Sm':    _format(float(results['sm'])),
        'MAE':   _format(float(results['mae'])),
        'MSE':   _format(float(results['mse'])),
        'wFm':   _format(float(results['wfm'])),
        'maxFm':  _format(float(results['fm']['curve'].max())),
        'meanFm': _format(float(results['fm']['curve'].mean())),
        'adpFm':  _format(float(results['fm']['adp'])),
        'maxEm':  _format(float(results['em']['curve'].max())),
        'meanEm': _format(float(results['em']['curve'].mean())),
        'adpEm':  _format(float(results['em']['adp'])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, help='e.g. DIS5K or COD')
    parser.add_argument('--methods', required=True, help='Comma-separated method names')
    parser.add_argument('--testsets', required=True, help='Comma-separated testset names')
    parser.add_argument('--pred_root', default=str(_REPO_ROOT / 'predictions'))
    parser.add_argument('--gt_root', default='/workspace/datasets/others/dis')
    parser.add_argument('--out',
                        default=str(_REPO_ROOT / 'BiRefNet2' / 'tools' / 'vis_res' / 'dataset_summary.csv'),
                        help='Where to write/append the summary csv.')
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    testsets = [t.strip() for t in args.testsets.replace('+', ',').split(',') if t.strip()]

    existing_rows, fields = _load_existing(args.out)
    print(f'Existing rows in {args.out}: {len(existing_rows)}')

    n_done = 0
    for m in methods:
        for ts in testsets:
            print(f'[{args.task}/{m}/{ts}] computing...')
            row = compute_one(args.task, m, ts, args.pred_root, args.gt_root, args.num_workers)
            if row is None:
                continue
            existing_rows[_row_key(args.task, m, ts)] = row
            n_done += 1
            # Save incrementally so a Ctrl-C doesn't lose all progress.
            _write_atomic(args.out, fields, existing_rows)

    print(f'\nWrote {n_done} (method × testset) rows. Total in file: {len(existing_rows)}')
    print(f'Output: {args.out}')


if __name__ == '__main__':
    main()
