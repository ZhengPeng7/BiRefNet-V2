#!/usr/bin/env python3
"""Build a persistent per-sample metric table for prediction comparison.

Layout:
  {scores_dir}/{TASK}/{metric}__{testset}.csv
  Each csv: rows = sample stems; columns = methods.

Correctness — how each metric's per-sample value is defined so that the
COLUMN MEAN reconciles exactly with the paper-style dataset-level metric:

  * Sm, MAE, MSE, wFm, meanFm, adpFm, meanEm, adpEm, HCE
      Per-image scalar. Dataset value = mean over images. Column mean == dataset.

  * maxFm, maxEm  ← the subtle ones
      Paper dataset maxFm = max over thresholds of the MEAN F-curve across
      images, attained at a single GLOBAL threshold t*. So the per-sample
      value stored here is F(t*, image) — that image's F-measure evaluated at
      the dataset-global optimal threshold (NOT each image's own best
      threshold). Then  mean_i F(t*, i) == mean_curve[t*] == dataset maxFm.
      t* is computed per (method, testset): a two-pass procedure — pass 1
      accumulates every image's 256-bin F/E curve, pass 2 indexes them at the
      argmax of the averaged curve.

Incremental by default:
  A given (method × testset) is skipped if the method's column is already
  populated for ALL samples present in predictions/. Pass --force to recompute.
  Re-running --methods X --force refreshes only X's column (and X's own t*);
  other methods' columns are preserved verbatim.

Usage:
  python tools/build_per_sample_metrics.py \\
      --methods BiRefNet2,BiRefNet,... \\
      --task DIS5K \\
      --testsets DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4 \\
      --metrics maxFm,wFm,Sm,MAE,MSE,maxEm,meanEm,adpEm,adpFm,meanFm,HCE
"""
import os
import sys
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Import from THIS tree (tools/..), not a hardcoded 'BiRefNet2' sibling — the old
# bootstrap silently imported the master tree's metrics inside experiment copies.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PKG_ROOT)
from metrics import (FMeasure, SMeasure, MAEMeasure, MSEMeasure, EMeasure,
                     WeightedFMeasure, HCEMeasure, _load_skeleton)
from utils.data import PRED_VALID_EXTENSIONS

# All metric names this tool can produce.
VALID_METRICS = {'maxFm', 'meanFm', 'adpFm', 'wFm', 'Sm', 'MAE', 'MSE',
                 'maxEm', 'meanEm', 'adpEm', 'HCE'}
# Metrics that require the dataset-global optimal threshold (two-pass).
GLOBAL_THRESHOLD_METRICS = {'maxFm', 'maxEm'}


def _csv_path(scores_dir, task, metric, testset):
    return os.path.join(scores_dir, task, f'{metric}__{testset}.csv')


def _read_table(path):
    """Read csv as (header_methods_in_order, dict[sample] -> dict[method] -> str_score).

    Strict: a row with the wrong cell count means the file was corrupted (e.g. a
    write interrupted mid-flight) — fail loudly instead of silently padding."""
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
            if len(r) != len(methods) + 1:
                raise SystemExit(f'Corrupt per-sample table {path} (row {r[0]!r} has '
                                 f'{len(r)} cells, expected {len(methods) + 1}) — '
                                 f'likely an interrupted write; delete the file and rerun.')
            stem = r[0]
            rows[stem] = {m: r[i + 1] for i, m in enumerate(methods)}
    return methods, rows


def _write_table(path, methods, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample'] + methods)
        for stem in sorted(rows.keys()):
            w.writerow([stem] + [rows[stem].get(m, '') for m in methods])


def _list_pred_stems(method_dir, testset):
    d = os.path.join(method_dir, testset)
    if not os.path.isdir(d):
        return []
    return sorted({os.path.splitext(f)[0] for f in os.listdir(d)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))})


def _compute_one_image(gt_path, pred_path, metrics):
    """Pass-1 per-image computation.

    Returns a dict holding the final scalar for every threshold-free metric,
    plus the raw 256-bin '_F_curve' / '_E_curve' when a max-* metric is needed
    (those are reduced to scalars later, against the dataset-global threshold).
    Returns None if gt or pred cannot be read.
    """
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        return None
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    if pred is None:
        return None
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

    need = set(metrics)
    out = {}

    if need & {'maxFm', 'meanFm', 'adpFm'}:
        fm = FMeasure()
        fm.step(pred=pred, gt=gt)
        r = fm.get_results()
        curve = np.asarray(r['fm']['curve'], dtype=np.float64)
        if 'maxFm' in need:
            out['_F_curve'] = curve            # reduced to maxFm in pass 2
        if 'meanFm' in need:
            out['meanFm'] = float(curve.mean())
        if 'adpFm' in need:
            out['adpFm'] = float(r['fm']['adp'])

    if need & {'maxEm', 'meanEm', 'adpEm'}:
        em = EMeasure()
        em.step(pred=pred, gt=gt)
        r = em.get_results()
        curve = np.asarray(r['em']['curve'], dtype=np.float64)
        if 'maxEm' in need:
            out['_E_curve'] = curve
        if 'meanEm' in need:
            out['meanEm'] = float(curve.mean())
        if 'adpEm' in need:
            out['adpEm'] = float(r['em']['adp'])

    if 'wFm' in need:
        wf = WeightedFMeasure()
        wf.step(pred=pred, gt=gt)
        out['wFm'] = float(wf.get_results()['wfm'])
    if 'Sm' in need:
        s = SMeasure()
        s.step(pred=pred, gt=gt)
        out['Sm'] = float(s.get_results()['sm'])
    if 'MAE' in need:
        m = MAEMeasure()
        m.step(pred=pred, gt=gt)
        out['MAE'] = float(m.get_results()['mae'])
    if 'MSE' in need:
        m = MSEMeasure()
        m.step(pred=pred, gt=gt)
        out['MSE'] = float(m.get_results()['mse'])
    if 'HCE' in need:
        gt_ske = _load_skeleton(gt_path, gt)
        h = HCEMeasure()
        h.step(pred=pred, gt=gt, gt_ske=gt_ske)
        out['HCE'] = float(h.get_results()['hce'])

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
    n_missing_gt = n_missing_pred = 0
    for stem in stems:
        gt_path = os.path.join(gt_dir, stem + '.png')
        if not os.path.exists(gt_path):
            n_missing_gt += 1
            continue
        # Resolve the actual prediction file (stems may come from .jpg/.jpeg too;
        # the old hardcoded '.png' silently dropped non-png predictions).
        pred_base = os.path.join(method_dir, testset, stem)
        pred_path = next((pred_base + ext for ext in PRED_VALID_EXTENSIONS
                          if os.path.exists(pred_base + ext)), None)
        if pred_path is None:
            n_missing_pred += 1
            continue
        valid.append((stem, gt_path, pred_path))
    if n_missing_gt or n_missing_pred:
        print(f'  [{method} | {testset}] [WARN] skipped {n_missing_gt} stem(s) without GT and '
              f'{n_missing_pred} without a readable prediction path — CSV/means cover a SUBSET.')
    if not valid:
        print(f'  [{method} | {testset}] no GT-paired samples, skipping.')
        return

    print(f'  [{method} | {testset}] computing {len(args.metrics)} metrics on {len(valid)} samples...')

    # ---- Pass 1: per-image (parallel). stem -> dict (scalars + raw curves) ----
    per_image = {}

    def _job(item):
        stem, gt_path, pred_path = item
        return stem, _compute_one_image(gt_path, pred_path, args.metrics)

    n_unreadable = 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(_job, it) for it in valid]
        for fut in tqdm(as_completed(futs), total=len(futs), dynamic_ncols=True,
                        desc=f'{method}/{testset}'):
            stem, res = fut.result()
            if res is None:
                n_unreadable += 1
            else:
                per_image[stem] = res
    if n_unreadable:
        print(f'  [{method} | {testset}] [WARN] {n_unreadable} sample(s) failed to load and were '
              f'skipped — CSV/means cover a SUBSET.')

    # ---- Pass 2: reduce max-* metrics at the dataset-global optimal threshold ----
    # t* = argmax of the averaged curve over all images of THIS (method, testset).
    for metric, curve_key in (('maxFm', '_F_curve'), ('maxEm', '_E_curve')):
        if metric not in args.metrics:
            continue
        stems_with = [s for s in per_image if curve_key in per_image[s]]
        if not stems_with:
            continue
        curves = np.stack([per_image[s][curve_key] for s in stems_with])  # (N, 256)
        t_star = int(curves.mean(axis=0).argmax())
        for s in stems_with:
            per_image[s][metric] = float(per_image[s][curve_key][t_star])
        print(f'    {metric}: global threshold t*={t_star}/{curves.shape[1]} '
              f'(dataset {metric}={curves.mean(axis=0)[t_star]:.6f})')

    # Final scores: keep only the requested metric scalars (drop raw curves).
    scores = {stem: {m: d.get(m) for m in args.metrics}
              for stem, d in per_image.items()}

    # ---- Write per-metric csv: merge into existing file, preserve other methods ----
    for metric in args.metrics:
        path = _csv_path(args.scores_dir, args.task, metric, testset)
        existing_methods, rows = _read_table(path)
        for stem in scores:
            rows.setdefault(stem, {})
        for stem, per_metric in scores.items():
            rows[stem][method] = _format_score(per_metric.get(metric))
        methods = list(existing_methods)
        if method not in methods:
            methods.append(method)
        _write_table(path, methods, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', required=True,
                        help='Comma-separated method names to compute')
    parser.add_argument('--task', default='DIS5K')
    parser.add_argument('--testsets', default='DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4',
                        help='Comma- or +-separated list')
    parser.add_argument('--metrics', default='maxFm,wFm,Sm,MAE,MSE,maxEm,meanEm,adpEm,adpFm,meanFm',
                        help='Comma-separated metric names (add HCE for DIS5K)')
    parser.add_argument('--pred_root', default=os.path.join(_REPO_ROOT, 'results', 'predictions'))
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

    unknown = [m for m in args.metrics if m not in VALID_METRICS]
    if unknown:
        sys.exit(f'Unknown metrics: {unknown}. Supported: {sorted(VALID_METRICS)}')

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
