#!/usr/bin/env python3
"""Training-free, GT-free post-processing targeting the #1 DIS failure
(openwork/thin-structure hole-filling FP). Two independent operators on the
saved soft prediction, both OFF by default in the pipeline (this is a
standalone prototype; adoption is a separate decision):

  carve: background-evidence hole carving. Build bg/fg color histograms from
         confident pred regions, then zero predicted-FG components whose color
         is decisively bg-like (log-likelihood-ratio margin + min area).
  snap:  guided-filter edge snapping (He et al., numpy/cv2 box filter) with the
         image as guide, aligning soft-mask edges to image edges.

Reads  {pred_dir}/{stem}.png (soft masks) + {img_dir}/{stem}.jpg
Writes {out_dir}/{stem}.png at the original pred resolution (drop-in for eval).

Example:
  cd BiRefNet2
  python tools/postproc_openwork.py \
      --pred_dir ../predictions/DIS5K/BiRefNet2/DIS-VD \
      --img_dir /workspace/datasets/others/dis/DIS5K/DIS-VD/im \
      --out_dir /tmp/pp_out/DIS-VD --carve --snap
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

_BINS = 16  # per-channel histogram bins for the bg/fg appearance models


def _hist3d(pix):
    idx = np.clip((pix * _BINS).astype(np.int32), 0, _BINS - 1)
    flat = idx[:, 0] * _BINS * _BINS + idx[:, 1] * _BINS + idx[:, 2]
    h = np.bincount(flat, minlength=_BINS ** 3).astype(np.float64) + 1.0  # Laplace
    return h / h.sum()


def carve(pred, img, lo=0.1, hi=0.9, margin=1.5, min_area_frac=2e-4, enclosed_only=False):
    bg_pix, fg_pix = img[pred < lo], img[pred > hi]
    if len(bg_pix) < 500 or len(fg_pix) < 500:
        return pred
    h_bg, h_fg = _hist3d(bg_pix), _hist3d(fg_pix)
    idx = np.clip((img * _BINS).astype(np.int32), 0, _BINS - 1)
    flat = idx[..., 0] * _BINS * _BINS + idx[..., 1] * _BINS + idx[..., 2]
    llr = np.log(h_bg[flat]) - np.log(h_fg[flat])
    cand = ((pred > 0.5) & (llr > margin)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    min_area = min_area_frac * pred.size
    if enclosed_only:
        # Outer background = pred-bg region connected to the image border; a
        # candidate is a hole only if fully surrounded by predicted FG (its
        # 1-px dilation never touches outer bg). Protects boundary-strip FG.
        bg = (pred <= 0.5).astype(np.uint8)
        nb, bl = cv2.connectedComponents(bg, connectivity=8)
        border_ids = set(np.unique(np.concatenate([bl[0], bl[-1], bl[:, 0], bl[:, -1]]))) - {0}
        outer_bg = np.isin(bl, list(border_ids))
    keep = np.zeros_like(cand)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = (lab == i).astype(np.uint8)
        if enclosed_only:
            ring = cv2.dilate(comp, np.ones((3, 3), np.uint8)) & ~comp
            if (ring.astype(bool) & outer_bg).any():
                continue
        keep |= comp
    return pred * (1.0 - keep)


def guided_filter(guide, src, r=16, eps=1e-3):
    ksize = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, ksize, borderType=cv2.BORDER_REFLECT)
    mean_i, mean_p = box(guide), box(src)
    cov = box(guide * src) - mean_i * mean_p
    var = box(guide * guide) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return np.clip(box(a) * guide + box(b), 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--subset', default=None, help='optional stem-list file; default = all preds')
    ap.add_argument('--carve', action='store_true')
    ap.add_argument('--snap', action='store_true')
    ap.add_argument('--carve_margin', type=float, default=1.5)
    ap.add_argument('--carve_min_area_frac', type=float, default=2e-4)
    ap.add_argument('--carve_enclosed_only', action='store_true')
    ap.add_argument('--snap_radius', type=int, default=16)
    ap.add_argument('--snap_eps', type=float, default=1e-3)
    args = ap.parse_args()
    if not (args.carve or args.snap):
        raise SystemExit('enable at least one of --carve / --snap')

    os.makedirs(args.out_dir, exist_ok=True)
    stems = ([l.strip() for l in open(args.subset) if l.strip()] if args.subset
             else sorted(p.stem for p in Path(args.pred_dir).glob('*.png')))
    done = 0
    for s in stems:
        pp = os.path.join(args.pred_dir, s + '.png')
        ip = os.path.join(args.img_dir, s + '.jpg')
        if not (os.path.isfile(pp) and os.path.isfile(ip)):
            continue
        pred = cv2.imread(pp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        if args.carve:
            pred = carve(pred, img, margin=args.carve_margin, min_area_frac=args.carve_min_area_frac,
                         enclosed_only=args.carve_enclosed_only)
        if args.snap:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            pred = guided_filter(gray, pred, r=args.snap_radius, eps=args.snap_eps)
        cv2.imwrite(os.path.join(args.out_dir, s + '.png'), (pred * 255).astype(np.uint8))
        done += 1
    print(f'post-processed {done}/{len(stems)} -> {args.out_dir}')


if __name__ == '__main__':
    main()
