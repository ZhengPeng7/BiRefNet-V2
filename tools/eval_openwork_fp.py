#!/usr/bin/env python3
"""Failure-aligned eval for the thin_struct group: mean FP%/FN% on the openwork subset.

The #1 systematic DIS failure (failure-driven diagnosis 2026-06-15) is openwork/thin-structure
hole-filling — the model fills see-through gaps of gates/scaffolds/cages/tubas (FP). Overall
maxFm dilutes this tail; this tool measures it DIRECTLY on the curated subset
(thin_struct/openwork_subset.txt). Mask-only (GPU-free). Lower FP% = better openwork carving.
Deliberately does NOT use any DINOv3-cosine leakage metric (the connectivity probe proved cosine
cannot tell openwork-FP from FG, so a cosine ranking is confounded for this exact failure).

Example:
  cd BiRefNet2
  python tools/eval_openwork_fp.py --testset DIS-VD \
      --pred_dirs C0_lap=../thin_struct/C0_lap/e_preds/C0_lap--epoch_50 \
                  C1_noscf=../thin_struct/C1_noscf/e_preds/C1_noscf--epoch_50 \
                  L2a=../thin_struct/L2a_thinloss/e_preds/L2a_thinloss--epoch_50
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.config import config  # noqa: E402

_DEFAULT_SUBSET = str(Path(__file__).resolve().parent.parent.parent / 'thin_struct' / 'openwork_subset.txt')


def load_bin(path, size=None):
    im = Image.open(path).convert('L')
    if size:
        im = im.resize(size, Image.NEAREST)
    return np.asarray(im) > 127


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dirs', nargs='+', required=True, help='NAME=PATH; PATH contains <stem>.png for the subset')
    ap.add_argument('--subset', default=_DEFAULT_SUBSET, help='file with one stem per line')
    ap.add_argument('--gt_root', default=None, help='default = config.data_root_dir/config.task')
    ap.add_argument('--testset', default='DIS-VD')
    args = ap.parse_args()

    gt_root = args.gt_root or os.path.join(config.data_root_dir, config.task)
    stems = [l.strip() for l in open(args.subset) if l.strip()]
    gt_dir = os.path.join(gt_root, args.testset, 'gt')
    print(f'subset: {len(stems)} stems | gt: {gt_dir}\n')

    print(f'{"method":24s} {"#have":>5} {"FP%↓":>7} {"FN%↓":>7}')
    for spec in args.pred_dirs:
        if '=' not in spec:
            sys.exit(f'--pred_dirs entry must be NAME=PATH, got {spec!r}')
        name, path = spec.split('=', 1)
        fps, fns = [], []
        for s in stems:
            gp = os.path.join(gt_dir, s + '.png')
            pp = os.path.join(path, s + '.png')
            if not (os.path.isfile(gp) and os.path.isfile(pp)):
                continue
            gt = load_bin(gp)
            H, W = gt.shape
            pr = load_bin(pp, (W, H))
            fps.append((pr & ~gt).sum() / max(pr.sum(), 1))
            fns.append((~pr & gt).sum() / max(gt.sum(), 1))
        if fps:
            print(f'{name:24s} {len(fps):5d} {100*np.mean(fps):7.1f} {100*np.mean(fns):7.1f}')
        else:
            print(f'{name:24s} {0:5d}   (no matching preds)')


if __name__ == '__main__':
    main()
