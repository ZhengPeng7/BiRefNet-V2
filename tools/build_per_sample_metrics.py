#!/usr/bin/env python3
"""Build a persistent per-sample metric table for prediction comparison.

Layout:
  {scores_dir}/{TASK}/{metric}__{testset}.csv
  Each csv: rows = sample stems; columns = methods.

Why per-sample, persisted as csv:
  Adding a new method later just appends a column — no re-evaluation of the
  ones already there. Downstream tools (e.g. find_ranked_samples_from_table.py)
  read these files and never recompute.

Incremental by default:
  A given (method × testset) is skipped if the method's column is already
  populated for ALL samples present in predictions/. Pass --force to recompute.

Usage:
  python tools/build_per_sample_metrics.py \\
      --methods MVANet,BiRefNet,IS-Net,PGNet,BASNet,HRNet \\
      --task DIS5K \\
      --testsets DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4 \\
      --metrics maxFm,wFm,Sm,MAE,MSE,maxEm,meanEm,adpEm,adpFm,meanFm
"""
import os
import sys
import argparse
import csv
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, 'BiRefNet2'))
from metrics import FMeasure, SMeasure, MAEMeasure, MSEMeasure, EMeasure, WeightedFMeasure


# kernel_name -> measure class
_KERNELS = {'F': FMeasure, 'WF': WeightedFMeasure, 'S': SMeasure,
            'MAE': MAEMeasure, 'MSE': MSEMeasure, 'E': EMeasure}

# metric_name -> (kernel_name, scalar extractor from kernel.get_results())
_METRIC_SPEC = {
    'maxFm':  ('F',   lambda r: float(r['fm']['curve'].max())),
    'meanFm': ('F',   lambda r: float(r['fm']['curve'].mean())),
    'adpFm':  ('F',   lambda r: float(r['fm']['adp'])),
    'wFm':    ('WF',  lambda r: float(r['wfm'])),
    'Sm':     ('S',   lambda r: float(r['sm'])),
    'MAE':    ('MAE', lambda r: float(r['mae'])),
    'MSE':    ('MSE', lambda r: float(r['mse'])),
    'maxEm':  ('E',   lambda r: float(r['em']['curve'].max())),
    'meanEm': ('E',   lambda r: float(r['em']['curve'].mean())),
    'adpEm':  ('E',   lambda r: float(r['em']['adp'])),
}


def _csv_path(scores_dir, task, metric, testset):
    return os.path.join(scores_dir, task, f'{metric}__{testset}.csv')


def _read_table(path):
    """Read csv as (header_methods_in_order, dict[sample] -> dict[method] -> str_score)."""
    if not os.path.exists(path):
        return [], {}
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or header[0] != 'sample':
            return [], {}
        methods = header[1:]
        rows = {}
        for r in reader:
            if not r:
                continue
            stem = r[0]
            rows[stem] = {m: r[i + 1] if i + 1 < len(r) else '' for i, m in enumerate(methods)}
    return methods, rows


def _write_table_atomic(path, methods, rows):
    """Atomic write: temp file in same dir + os.replace."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', suffix='.csv', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['sample'] + methods)
            for stem in sorted(rows.keys()):
                w.writerow([stem] + [rows[stem].get(m, '') for m in methods])
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _list_pred_stems(method_dir, testset):
    d = os.path.join(method_dir, testset)
    if not os.path.isdir(d):
        return []
    return sorted({os.path.splitext(f)[0] for f in os.listdir(d)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))})


def _compute_all_metrics_one_sample(gt_path, pred_path, metrics):
    """Load gt + pred once, compute every requested metric. Returns dict[metric] -> float or None."""
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        return None
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if pred is None:
        return None
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

    # One kernel instance per unique kernel needed (avoid recomputing F twice for maxFm+adpFm)
    needed_kernels = {_METRIC_SPEC[m][0] for m in metrics}
    kernel_results = {}
    for kn in needed_kernels:
        meas = _KERNELS[kn]()
        meas.step(pred=pred, gt=gt)
        kernel_results[kn] = meas.get_results()

    out = {}
    for m in metrics:
        kn, ext = _METRIC_SPEC[m]
        try:
            out[m] = ext(kernel_results[kn])
        except Exception:
            out[m] = None
    return out


def _format_score(s):
    if s is None or (isinstance(s, float) and (np.isnan(s) or np.isinf(s))):
        return ''
    return f'{s:.6f}'


def _method_already_complete(scores_dir, task, metrics, testset, method, stems):
    """True iff every (metric, stem) in this testset already has a value for `method`."""
    for metric in metrics:
        path = _csv_path(scores_dir, task, metric, testset)
        if not os.path.exists(path):
            return False
        existing_methods, rows = _read_table(path)
        if method not in existing_methods:
            return False
        for stem in stems:
            v = rows.get(stem, {}).get(method, '')
            if v == '':
                return False
    return True


def process_method_testset(args, method, testset):
    method_dir = os.path.join(args.pred_root, args.task, method)
    stems = _list_pred_stems(method_dir, testset)
    if not stems:
        print(f'  [{method} | {testset}] no predictions found, skipping.')
        return

    if not args.force and _method_already_complete(args.scores_dir, args.task, args.metrics,
                                                   testset, method, stems):
        print(f'  [{method} | {testset}] already complete ({len(stems)} samples), skipping.')
        return

    gt_dir = os.path.join(args.gt_root, args.task, testset, 'gt')
    valid = []
    for stem in stems:
        gt_path = os.path.join(gt_dir, stem + '.png')
        pred_path = os.path.join(method_dir, testset, stem + '.png')
        if os.path.exists(gt_path):
            valid.append((stem, gt_path, pred_path))
    if not valid:
        print(f'  [{method} | {testset}] no GT-paired samples, skipping.')
        return

    print(f'  [{method} | {testset}] computing {len(args.metrics)} metrics on {len(valid)} samples...')

    # stem -> dict[metric] -> float
    scores = {}

    def _job(item):
        stem, gt_path, pred_path = item
        return stem, _compute_all_metrics_one_sample(gt_path, pred_path, args.metrics)

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(_job, it) for it in valid]
        for fut in tqdm(as_completed(futs), total=len(futs), dynamic_ncols=True,
                        desc=f'{method}/{testset}'):
            stem, res = fut.result()
            if res is None:
                continue
            scores[stem] = res

    # Write per-metric csv: merge into existing file if present
    for metric in args.metrics:
        path = _csv_path(args.scores_dir, args.task, metric, testset)
        existing_methods, rows = _read_table(path)

        # Ensure every collected stem has a row (might be new)
        for stem in scores:
            rows.setdefault(stem, {})

        # Update this method's column
        for stem, per_metric in scores.items():
            rows[stem][method] = _format_score(per_metric.get(metric))

        # Method order: keep existing order, append new methods (= reproducible)
        methods = list(existing_methods)
        if method not in methods:
            methods.append(method)

        _write_table_atomic(path, methods, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', required=True,
                        help='Comma-separated method names to compute (e.g. MVANet,BiRefNet,IS-Net)')
    parser.add_argument('--task', default='DIS5K')
    parser.add_argument('--testsets', default='DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4',
                        help='Comma- or +-separated list')
    parser.add_argument('--metrics', default='maxFm,wFm,Sm,MAE,MSE,maxEm,meanEm,adpEm,adpFm,meanFm',
                        help='Comma-separated metric names')
    parser.add_argument('--pred_root', default=os.path.join(_REPO_ROOT, 'predictions'))
    parser.add_argument('--gt_root', default='/workspace/datasets/others/dis')
    parser.add_argument('--scores_dir',
                        default=os.path.join(_REPO_ROOT, 'BiRefNet2', 'tools', 'vis_res', 'per_sample_metrics'),
                        help='Where csv tables are persisted')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if (method × testset) already complete')
    args = parser.parse_args()

    args.methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    args.testsets = [t.strip() for t in args.testsets.replace('+', ',').split(',') if t.strip()]
    args.metrics = [m.strip() for m in args.metrics.split(',') if m.strip()]

    unknown = [m for m in args.metrics if m not in _METRIC_SPEC]
    if unknown:
        sys.exit(f'Unknown metrics: {unknown}. Supported: {sorted(_METRIC_SPEC)}')

    for m in args.methods:
        if not os.path.isdir(os.path.join(args.pred_root, args.task, m)):
            sys.exit(f'Missing prediction dir: {os.path.join(args.pred_root, args.task, m)}')

    print(f'Methods:   {args.methods}')
    print(f'Testsets:  {args.testsets}')
    print(f'Metrics:   {args.metrics}')
    print(f'Scores in: {os.path.join(args.scores_dir, args.task)}')
    print()

    for method in args.methods:
        for testset in args.testsets:
            process_method_testset(args, method, testset)

    print('\nDone.')


if __name__ == '__main__':
    main()
