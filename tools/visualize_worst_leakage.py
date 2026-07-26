#!/usr/bin/env python3
"""Visualize worst-leakage cases identified by `eval_semantic_leakage.py`.

Reads the per-image CSV produced by the leakage evaluator and, for each
(method, testset) pair, picks the top-N images with highest `fp_leak_ratio`
(or another count-based indicator via --rank_by). For each picked image,
writes a composite PNG with 4 panels:
    [original image | GT | pred | FP/FN overlay on image]

Output filenames embed (rank, indicator, image_stem) so worst cases can be
sorted at a glance.

Usage:
    cd BiRefNet2
    python tools/visualize_worst_leakage.py \\
        --csv e_results/semantic_leakage_per_image.csv \\
        --pred_dirs "Ours=e_preds/<run>--epoch_50" \\
                    "DiffDIS=../results/predictions/DIS5K/DiffDIS" \\
                    "BiRefNet=../results/predictions/DIS5K/BiRefNet" \\
        --gt_root <DATASET_ROOT>/DIS5K \\
        --output_dir e_results/leakage_worst_vis \\
        --top_n 20

All paths are arguments (no defaults), so relative ones resolve against your cwd.

The script is GPU-free (pure PIL/NumPy) so it can run while the box is busy.
"""
import argparse
import csv
import os
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_pred_dirs(specs):
    out = []
    for s in specs:
        if '=' not in s:
            raise SystemExit(f'--pred_dirs must be NAME=PATH: {s!r}')
        name, path = s.split('=', 1)
        out.append((name, os.path.abspath(os.path.expanduser(path))))
    return out


def find_image(im_dir, stem):
    cand = glob(os.path.join(im_dir, stem + '.*'))
    return cand[0] if cand else None


def load_resize(path, size, mode='RGB', resample=Image.BILINEAR):
    img = Image.open(path).convert(mode)
    return img.resize((size, size), resample)


def to_arr(img):
    return np.asarray(img)


def make_overlay(img_rgb_arr, pred_arr, gt_arr):
    """img RGB uint8 (H,W,3); pred/gt grayscale uint8 (H,W). Return RGB overlay.
    FP (pred>127 ∧ gt<128) painted red; FN (gt>127 ∧ pred<128) painted blue.
    """
    fp = (pred_arr > 127) & (gt_arr <= 127)
    fn = (gt_arr > 127) & (pred_arr <= 127)
    out = img_rgb_arr.copy()
    # Red overlay 60% strength on FP
    out[fp] = (0.4 * out[fp] + 0.6 * np.array([255, 60, 60])).astype(np.uint8)
    # Blue overlay 60% on FN
    out[fn] = (0.4 * out[fn] + 0.6 * np.array([60, 60, 255])).astype(np.uint8)
    return out


def composite(img_rgb, gt_rgb, pred_rgb, overlay_rgb, label):
    """Stack 4 panels horizontally with a label strip on top."""
    panels = [img_rgb, gt_rgb, pred_rgb, overlay_rgb]
    h = panels[0].height
    w = sum(p.width for p in panels) + 3 * 4  # 4-pixel gap
    band = 28
    out = Image.new('RGB', (w, h + band), 'white')
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    except Exception:
        font = ImageFont.load_default()
    draw.text((4, 6), label, fill='black', font=font)
    x = 0
    for p in panels:
        out.paste(p, (x, band))
        x += p.width + 4
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', required=True,
                    help='per-image CSV from eval_semantic_leakage.py')
    ap.add_argument('--pred_dirs', nargs='+', required=True,
                    help='NAME=PATH form, where PATH/<testset>/<stem>.png is a pred mask')
    ap.add_argument('--gt_root', required=True,
                    help='dataset root containing <testset>/{im,gt}/')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--rank_by', default='fp_leak_ratio',
                    choices=['fp_leak_ratio', 'leak_per_img_permil', 'abs_leak'],
                    help='which indicator (CSV column from eval_semantic_leakage.py) to sort worst-cases by (higher = worse)')
    ap.add_argument('--top_n', type=int, default=10)
    ap.add_argument('--min_fp_count', type=int, default=5,
                    help='exclude tiny-FP images (their leak ratios are noisy)')
    ap.add_argument('--vis_size', type=int, default=512)
    ap.add_argument('--testsets', nargs='*', default=None,
                    help='restrict to these testsets; default = all in CSV')
    args = ap.parse_args()

    pred_dirs = dict(parse_pred_dirs(args.pred_dirs))

    rows = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise SystemExit('CSV is empty')

    if args.testsets:
        rows = [r for r in rows if r['testset'] in args.testsets]
    rows = [r for r in rows if int(r['fp_count']) >= args.min_fp_count]
    if not rows:
        raise SystemExit('No rows pass min_fp_count filter')

    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['method'], r['testset'])].append(r)

    n_written = 0
    for (method, testset), gr in grouped.items():
        try:
            sub = sorted(gr, key=lambda r: -float(r[args.rank_by]))
        except KeyError:
            print(f'  [skip] {method}/{testset}: column {args.rank_by} not in CSV')
            continue
        sub = sub[:args.top_n]

        if method not in pred_dirs:
            print(f'  [skip] no pred_dir for method={method}')
            continue
        pred_root = pred_dirs[method]
        out_dir = os.path.join(args.output_dir, method, testset)
        os.makedirs(out_dir, exist_ok=True)

        gt_dir = os.path.join(args.gt_root, testset, 'gt')
        im_dir = os.path.join(args.gt_root, testset, 'im')

        for rank, r in enumerate(sub, 1):
            stem = r['image']
            im_path = find_image(im_dir, stem)
            gt_path = os.path.join(gt_dir, stem + '.png')
            pred_path = os.path.join(pred_root, testset, stem + '.png')
            missing = [p for p in (im_path, gt_path, pred_path) if not p or not os.path.isfile(p)]
            if missing:
                print(f'  [warn] {method}/{testset}/{stem}: missing inputs')
                continue

            sz = args.vis_size
            img = load_resize(im_path, sz, 'RGB')
            gt = load_resize(gt_path, sz, 'L', resample=Image.NEAREST)
            pred = load_resize(pred_path, sz, 'L', resample=Image.NEAREST)
            overlay = Image.fromarray(
                make_overlay(to_arr(img), to_arr(pred), to_arr(gt))
            )
            label = (f'{method} | {testset} | rank={rank} '
                     f'{args.rank_by}={float(r[args.rank_by]):.4f} '
                     f'fp={r["fp_count"]} gt={r["gt_count"]} '
                     f'pred={r["pred_count"]}')

            out_path = os.path.join(
                out_dir,
                f'r{rank:02d}_lk{float(r[args.rank_by]):.3f}_{stem[:60]}.png',
            )
            comp = composite(img, gt.convert('RGB'), pred.convert('RGB'), overlay, label)
            comp.save(out_path)
            n_written += 1

    print(f'Wrote {n_written} composite PNGs under {args.output_dir}')


if __name__ == '__main__':
    main()
