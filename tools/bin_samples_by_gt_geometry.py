#!/usr/bin/env python3
"""Deterministic GT-mask geometry features + structural auto-binning for a
find_ranked_samples_from_table run. This is the reproducible FIRST PASS of the
visual categorization step: it proposes a category per sample from objective
GT-mask geometry, then a vision pass corrects mis-bins, adds non-computable
categories, and ranks within each category by visual impact.

Reads:  {run_dir}/{testset}/individual/{stem}/gt.png        (per-sample GT masks)
Writes: {run_dir}/geom_features.csv   (per sample: features + auto_category)
        {run_dir}/montage_{NN_category}.png   (with --montage; vertical stack of
            each category's concat.png, for one-glance visual review)

Per-GT-mask features (binary mask, foreground = bright):
  fg_ratio     foreground px / total px
  n_cc         # foreground connected components
  n_holes      # holes (interior background regions) summed over all components
  compactness  total_perimeter^2 / (4*pi*total_area)   (1 = disk; large = thin/fragmented)
  solidity     total_area / convex_hull_area            (low = openwork)
  aspect       minAreaRect long/short side over all foreground points

Taxonomy is task-selectable (--taxonomy dis5k|cod). Thresholds are explicit CLI
flags so they can be re-tuned per dataset; the printed distribution helps pick them.
DIS5K objects are mostly large complex man-made shapes (no tiny class); COD adds
size/topology axes. Do NOT blindly reuse one task's taxonomy on another.
"""
import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np


def gt_geometry(mask):
    """mask: uint8 HxW, foreground bright. Returns dict of geometry features."""
    bw = (mask > 127).astype(np.uint8)
    h, w = bw.shape
    total = h * w
    area = int(bw.sum())
    if area == 0:
        return dict(fg_ratio=0.0, n_cc=0, n_holes=0,
                    compactness=0.0, solidity=0.0, aspect=0.0)

    # connected components (foreground)
    n_cc = int(cv2.connectedComponents(bw, connectivity=8)[0] - 1)

    # holes = inner contours (parent != -1) via CCOMP hierarchy
    _, hierarchy = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_holes = int(sum(1 for hrow in hierarchy[0] if hrow[3] != -1)) if hierarchy is not None else 0

    # compactness from OUTER contours only (holes must NOT inflate the perimeter,
    # else any meshy object explodes; mesh-ness is captured by n_holes instead).
    outer, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer_perim = sum(cv2.arcLength(c, True) for c in outer)
    compactness = (outer_perim ** 2) / (4.0 * math.pi * area) if area > 0 else 0.0

    pts = cv2.findNonZero(bw)
    hull = cv2.convexHull(pts)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0
    (_, (rw, rh), _) = cv2.minAreaRect(pts)
    aspect = (max(rw, rh) / min(rw, rh)) if min(rw, rh) > 0 else 0.0

    return dict(fg_ratio=area / total, n_cc=n_cc, n_holes=n_holes,
                compactness=compactness, solidity=solidity, aspect=aspect)


def categorize_dis5k(f, a):
    """DIS5K taxonomy. Priority cascade (first match wins). Thresholds from `a`."""
    if f['compactness'] > a.thin_compactness:
        return 'thin_filament'
    if f['n_holes'] >= a.lattice_holes:
        return 'dense_lattice'
    if f['solidity'] < a.openwork_solidity and f['n_holes'] >= 1:
        return 'openwork_frame'
    if (f['fg_ratio'] >= a.solid_fg and f['solidity'] >= a.solid_solidity
            and f['n_holes'] <= a.solid_holes):
        return 'large_solid'
    return 'unassigned'        # let the vision pass decide


def categorize_cod(f, a):
    """COD taxonomy: size + topology + shape axes."""
    if f['fg_ratio'] < a.tiny_fg:
        return 'tiny_target'
    if f['n_cc'] >= a.multi_cc:
        return 'multi_component'
    if f['solidity'] < a.openwork_solidity:
        return 'openwork_frame'
    if f['fg_ratio'] >= a.solid_fg and f['solidity'] >= a.solid_solidity:
        return 'large_solid'
    return 'compact_camouflage'


TAXONOMIES = {'dis5k': categorize_dis5k, 'cod': categorize_cod}


def build_montage(run_dir, cat, stems_by_ts, max_w=1400):
    """Vertical stack of each sample's concat.png for one category."""
    rows = []
    for ts, stem in stems_by_ts:
        p = Path(run_dir) / ts / 'concat' / f'{stem}.png'
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        scale = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, max(1, int(img.shape[0] * scale))))
        rows.append(img)
        rows.append(np.full((6, max_w, 3), 200, np.uint8))
    return np.vstack(rows[:-1]) if rows else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', required=True,
                    help='find_ranked_samples_from_table.py output dir')
    ap.add_argument('--taxonomy', choices=sorted(TAXONOMIES), default='dis5k')
    ap.add_argument('--montage', action='store_true',
                    help='Also write montage_{NN_category}.png for visual review.')
    # DIS5K + shared thresholds (tunable; print distribution to recalibrate)
    ap.add_argument('--thin_compactness', type=float, default=38.0)
    ap.add_argument('--lattice_holes', type=int, default=8)
    ap.add_argument('--openwork_solidity', type=float, default=0.5)
    ap.add_argument('--solid_fg', type=float, default=0.15)
    ap.add_argument('--solid_solidity', type=float, default=0.55)
    ap.add_argument('--solid_holes', type=int, default=5)
    # COD-only thresholds
    ap.add_argument('--tiny_fg', type=float, default=0.01)
    ap.add_argument('--multi_cc', type=int, default=3)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f'run_dir not found: {run_dir}')
    categorize = TAXONOMIES[args.taxonomy]

    rows = []
    for ts_dir in sorted(run_dir.iterdir()):
        indiv = ts_dir / 'individual'
        if not indiv.is_dir():
            continue
        for stem_dir in sorted(indiv.iterdir()):
            gt = cv2.imread(str(stem_dir / 'gt.png'), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                continue
            f = gt_geometry(gt)
            cat = categorize(f, args)
            rows.append(dict(testset=ts_dir.name, stem=stem_dir.name,
                             auto_category=cat, **f))

    if not rows:
        raise SystemExit('No GT masks found under {run_dir}/*/individual/*/gt.png')

    # write features csv
    cols = ['testset', 'stem', 'auto_category',
            'fg_ratio', 'n_cc', 'n_holes', 'compactness', 'solidity', 'aspect']
    out_csv = run_dir / 'geom_features.csv'
    with open(out_csv, 'w', newline='') as fh:
        wri = csv.DictWriter(fh, fieldnames=cols)
        wri.writeheader()
        for r in rows:
            wri.writerow({k: (f'{r[k]:.4f}' if isinstance(r[k], float) else r[k]) for k in cols})

    # distribution print (helps re-tune thresholds + plan top-3 per category)
    from collections import Counter, defaultdict
    dist = Counter(r['auto_category'] for r in rows)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r['auto_category']].append((r['testset'], r['stem']))
    print(f'Geometry features → {out_csv}')
    print(f'Taxonomy: {args.taxonomy} | {len(rows)} samples')
    for cat in sorted(dist):
        print(f'  {cat:18s} {dist[cat]:3d}')

    if args.montage:
        idx = {c: i + 1 for i, c in enumerate(sorted(k for k in by_cat if k != 'unassigned'))}
        for cat, members in by_cat.items():
            m = build_montage(run_dir, cat, members)
            if m is not None:
                nn = idx.get(cat, 99)
                p = run_dir / f'montage_{nn:02d}_{cat}.png'
                cv2.imwrite(str(p), m)
                print(f'  montage → {p.name}  ({len(members)} samples)')


if __name__ == '__main__':
    main()
