#!/usr/bin/env python3
"""Deterministically (re)build the openwork/thin-structure failure subset.

Selects stems from a testset's GT masks by explicit geometry rules (reusing
bin_samples_by_gt_geometry.gt_geometry), unions them with the curated seed
stems, and writes one stem per line (stems may contain '#', so no comment
syntax is allowed in the file). Consumed by tools/eval_openwork_fp.py.

Selection (first match wins, thresholds are flags). Hole evidence is AREA-based:
DIS5K GT anti-aliasing yields many 1-5px speckle holes, so raw n_holes is
non-discriminative (n_holes>=8 matches 342/470 on DIS-VD). We use
  hole_frac  = enclosed-bg area / fg area   (fill outer contours minus fg)
  n_big_holes = holes with area >= big_hole_frac * fg area
Rules (first match wins; optional legs default OFF because DIS-VD is dominated
by complex low-solidity objects — solidity p50=0.385, hole_frac p75=0.68 — so
any multi-leg union stays >200/470; calibration 2026-07-07):
  frame:    hole_frac >= frame_hole_frac   [default 1.0 -> 76/470 on DIS-VD]
  openwork: hole_frac >= min_hole_frac and n_big_holes >= min_big_holes  [off by default]
  thin:     compactness > thin_compactness                               [off by default]

Example:
  cd BiRefNet2
  python tools/build_openwork_subset.py --dry_run          # distribution only
  python tools/build_openwork_subset.py                    # write tools/data/openwork_subset.txt
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs.config import config  # noqa: E402
from bin_samples_by_gt_geometry import gt_geometry  # noqa: E402

_DATA = Path(__file__).resolve().parent / 'data'


def hole_stats(mask, big_hole_frac):
    """Area-based hole evidence: (hole_frac, n_big_holes)."""
    bw = (mask > 127).astype(np.uint8)
    area = int(bw.sum())
    if area == 0:
        return 0.0, 0
    outer, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(bw)
    cv2.drawContours(filled, outer, -1, 1, thickness=cv2.FILLED)
    holes = (filled == 1) & (bw == 0)
    n, _, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    big = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= big_hole_frac * area)
    return float(holes.sum()) / area, big


def classify(f, hf, nb, a):
    if hf >= a.frame_hole_frac:
        return 'frame'
    if a.min_hole_frac is not None and hf >= a.min_hole_frac and nb >= a.min_big_holes:
        return 'openwork'
    if a.thin_compactness is not None and f['compactness'] > a.thin_compactness:
        return 'thin'
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--testset', default='DIS-VD')
    ap.add_argument('--gt_root', default=None, help='default = config.data_root_dir/config.task')
    ap.add_argument('--seed_subset', default=str(_DATA / 'openwork_subset_seed15.txt'))
    ap.add_argument('--out', default=str(_DATA / 'openwork_subset.txt'))
    ap.add_argument('--frame_hole_frac', type=float, default=1.0)
    ap.add_argument('--min_hole_frac', type=float, default=None)
    ap.add_argument('--min_big_holes', type=int, default=2)
    ap.add_argument('--big_hole_frac', type=float, default=0.005)
    ap.add_argument('--thin_compactness', type=float, default=None)
    ap.add_argument('--dry_run', action='store_true', help='print distribution, write nothing')
    args = ap.parse_args()

    gt_root = args.gt_root or os.path.join(config.data_root_dir, config.task)
    gt_dir = Path(gt_root) / args.testset / 'gt'
    seeds = [l.strip() for l in open(args.seed_subset) if l.strip()] if os.path.isfile(args.seed_subset) else []

    picked, counts, hole_fracs = {}, {'frame': 0, 'openwork': 0, 'thin': 0}, []
    stems = sorted(p.stem for p in gt_dir.glob('*.png'))
    for s in stems:
        gt = cv2.imread(str(gt_dir / f'{s}.png'), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        hf, nb = hole_stats(gt, args.big_hole_frac)
        hole_fracs.append(hf)
        cat = classify(gt_geometry(gt), hf, nb, args)
        if cat:
            picked[s] = cat
            counts[cat] += 1

    missing_seeds = [s for s in seeds if s not in stems]
    if missing_seeds:
        sys.exit(f'seed stems missing from {gt_dir}: {missing_seeds}')
    seeds_unmatched = [s for s in seeds if s not in picked]
    final = sorted(set(picked) | set(seeds))

    q = np.percentile(np.asarray(hole_fracs), [50, 75, 90, 95])
    print(f'hole_frac percentiles p50/p75/p90/p95: {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}/{q[3]:.3f}')
    print(f'testset {args.testset}: {len(stems)} GTs | rule-picked {len(picked)} '
          f'(frame {counts["frame"]} / openwork {counts["openwork"]} / thin {counts["thin"]}) '
          f'| seeds {len(seeds)} ({len(seeds_unmatched)} not rule-covered) | final {len(final)}')
    for s in seeds_unmatched:
        print(f'  seed outside rules: {s}')
    if not args.dry_run:
        with open(args.out, 'w') as fh:
            fh.write('\n'.join(final) + '\n')
        print(f'wrote {args.out} ({len(final)} stems)')


if __name__ == '__main__':
    main()
