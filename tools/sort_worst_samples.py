"""
Sort and visualize worst-performing samples by per-image metric.

Given prediction folder(s), this script:
1. Computes per-image metric (maxFm or MAE) for each sample using the first pred_root
2. Ranks all samples from worst to best
3. Saves top-N worst samples as horizontal concat images (original | GT | pred_1 [| pred_2 | ...])

Usage:
    cd BiRefNetv2

    # Auto-detect pred_root and datasets from config:
    python tools/sort_worst_samples.py

    # Specify pred_root and datasets manually:
    python tools/sort_worst_samples.py \
        --pred_root e_preds/BiRefNetv2--epoch_50 \
        --dataset DIS-VD DIS-TE1 \
        --top_n 10

    # Compare multiple methods:
    python tools/sort_worst_samples.py \
        --pred_root e_preds/method_A--epoch_50 e_preds/method_B--epoch_50 \
        --dataset DIS-VD \
        --top_n 10
"""

import os
import re
import sys
import argparse
import numpy as np
from glob import glob
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from configs.config import config
from metrics import FMeasure, MAEMeasure, _prepare_data


def find_default_pred_root(e_preds_dir='e_preds'):
    """Find the best default pred_root: first group (sorted), max epoch."""
    if not os.path.isdir(e_preds_dir):
        return None
    subdirs = [d for d in os.listdir(e_preds_dir)
               if os.path.isdir(os.path.join(e_preds_dir, d)) and '--epoch_' in d]
    if not subdirs:
        return None
    groups = {}
    for d in subdirs:
        group_name, epoch_str = d.rsplit('--epoch_', 1)
        match = re.match(r'(\d+)', epoch_str)
        if match:
            groups.setdefault(group_name, []).append((int(match.group(1)), d))
    if not groups:
        return None
    first_group = sorted(groups.keys())[0]
    best = max(groups[first_group], key=lambda x: x[0])
    return os.path.join(e_preds_dir, best[1])


def load_pred_gt(pred_path, gt_path):
    """Load and prepare pred/gt pair for metric computation."""
    pred = np.array(Image.open(pred_path).convert('L')).astype(np.float64) / 255
    gt = np.array(Image.open(gt_path).convert('L')).astype(np.float64)
    if pred.shape != gt.shape:
        pred = np.array(Image.open(pred_path).convert('L').resize(
            (gt.shape[1], gt.shape[0]), Image.BILINEAR
        )).astype(np.float64) / 255
    return _prepare_data(pred, gt)


def make_comparison_image(im_path, gt_path, pred_paths, height=384):
    """Create horizontal concat: original | GT | pred_1 [| pred_2 | ...]."""
    im = Image.open(im_path).convert('RGB')
    gt = Image.open(gt_path).convert('L')

    aspect = im.width / im.height
    w = int(height * aspect)

    im = im.resize((w, height), Image.BILINEAR)
    gt = gt.resize((w, height), Image.BILINEAR)
    gt_rgb = Image.merge('RGB', [gt, gt, gt])

    panels = [im, gt_rgb]

    for pred_path in pred_paths:
        if pred_path and os.path.isfile(pred_path):
            pred = Image.open(pred_path).convert('L').resize((w, height), Image.BILINEAR)
            panels.append(Image.merge('RGB', [pred, pred, pred]))

    total_w = sum(p.width for p in panels)
    concat = Image.new('RGB', (total_w, height))
    x_offset = 0
    for p in panels:
        concat.paste(p, (x_offset, 0))
        x_offset += p.width
    return concat


def main():
    parser = argparse.ArgumentParser(description='Sort and visualize worst-performing samples')
    parser.add_argument('--pred_root', nargs='+', default=None,
                        help='Prediction root folder(s). First one is used for ranking. (default: auto-detect from e_preds/)')
    parser.add_argument('--dataset', nargs='+', default=None,
                        help='Sub-dataset name(s) (default: from config.testsets)')
    parser.add_argument('--data_root', default=None, help='Data root (default: from config)')
    parser.add_argument('--top_n', type=int, default=10, help='Number of worst samples to visualize (<=0 for all)')
    parser.add_argument('--output_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vis_res', 'worst_samples'),
                        help='Output directory for visualizations (default: tools/vis_res/worst_samples/)')
    parser.add_argument('--metric', default='maxFm', choices=['maxFm', 'MAE'], help='Metric to rank by')
    args = parser.parse_args()

    data_root = args.data_root or config.data_root_dir
    task = config.task

    # Resolve pred_root default
    pred_roots = args.pred_root
    if pred_roots is None:
        default_pred = find_default_pred_root()
        if default_pred is None:
            print('Error: e_preds/ not found or empty, please specify --pred_root')
            sys.exit(1)
        pred_roots = [default_pred]
        print(f'Auto-detected pred_root: {default_pred}')

    # Resolve dataset default
    datasets = args.dataset if args.dataset is not None else config.testsets.split(',')

    for dataset in datasets:
        print(f'\n{"="*80}')
        print(f'Processing dataset: {dataset}')
        print(f'{"="*80}')

        gt_dir = os.path.join(data_root, task, dataset, 'gt')
        im_dir = os.path.join(data_root, task, dataset, 'im')
        pred_dirs = [os.path.join(pr, dataset) for pr in pred_roots]

        if not os.path.isdir(pred_dirs[0]):
            print(f'Warning: primary prediction dir not found: {pred_dirs[0]}, skipping')
            continue
        if not os.path.isdir(gt_dir):
            print(f'Warning: GT dir not found: {gt_dir}, skipping')
            continue

        gt_files = sorted(glob(os.path.join(gt_dir, '*')))
        print(f'Found {len(gt_files)} GT images in {gt_dir}')
        print(f'Ranking by: {pred_roots[0]}')
        if len(pred_roots) > 1:
            print(f'Comparing with: {", ".join(pred_roots[1:])}')

        scores = []
        for gt_path in tqdm(gt_files, desc='Computing scores'):
            fname = os.path.basename(gt_path)
            fname_noext = os.path.splitext(fname)[0]

            pred_candidates = glob(os.path.join(pred_dirs[0], fname_noext + '.*'))
            if not pred_candidates:
                print(f'  Warning: no pred found for {fname}, skipping')
                continue
            pred_path = pred_candidates[0]

            pred, gt = load_pred_gt(pred_path, gt_path)
            if args.metric == 'maxFm':
                fm = FMeasure()
                _, _, changeable_fms = fm.cal_pr(pred=pred, gt=gt)
                score = changeable_fms.max()
            elif args.metric == 'MAE':
                score = -np.mean(np.abs(pred - gt.astype(np.float64)))

            scores.append({
                'fname': fname,
                'fname_noext': fname_noext,
                'score': score,
                'gt_path': gt_path,
            })

        scores.sort(key=lambda x: x['score'])

        n = len(scores) if args.top_n <= 0 else min(args.top_n, len(scores))

        print(f'\n{"Rank":<6} {"maxFm" if args.metric == "maxFm" else "MAE":<10} {"Filename"}')
        print('-' * 80)
        for i, s in enumerate(scores[:n]):
            display_score = s['score'] if args.metric == 'maxFm' else -s['score']
            print(f'{i+1:<6} {display_score:<10.4f} {s["fname"]}')

        output_dir = os.path.join(args.output_dir, dataset)
        os.makedirs(output_dir, exist_ok=True)

        for i, s in enumerate(scores[:n]):
            im_candidates = glob(os.path.join(im_dir, s['fname_noext'] + '.*'))
            if not im_candidates:
                print(f'  Warning: no original image found for {s["fname"]}, skipping visualization')
                continue
            im_path = im_candidates[0]

            all_pred_paths = []
            for pd in pred_dirs:
                candidates = glob(os.path.join(pd, s['fname_noext'] + '.*'))
                all_pred_paths.append(candidates[0] if candidates else None)

            concat = make_comparison_image(im_path, s['gt_path'], all_pred_paths)

            display_score = s['score'] if args.metric == 'maxFm' else -s['score']
            out_name = f'rank{i+1:02d}_{display_score:.4f}_{s["fname_noext"]}.png'
            concat.save(os.path.join(output_dir, out_name))

        print(f'Saved {n} visualizations to {output_dir}/')


if __name__ == '__main__':
    main()
