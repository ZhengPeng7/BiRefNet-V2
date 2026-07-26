#!/usr/bin/env python3
"""Semantic Leakage metric — a reusable yardstick for mask semantic purity.

Quantifies how much a prediction mask leaks into pixels that are semantically
dissimilar (in frozen DINOv3-L feature space) to the GT foreground — the
problem SCF was designed to address. Designed to be orthogonal to maxFm / MAE
so that *any* future regularization approach can be compared on the same
yardstick.

Run from BiRefNet2/ as cwd so master configs/backbones resolve:
  cd BiRefNet2
  python tools/eval_semantic_leakage.py \\
      --pred_dirs "Ours=e_preds/<run>--epoch_50" \\
                  "DiffDIS=../results/predictions/DIS5K/DiffDIS" \\
      --gt_root <DATASET_ROOT>/DIS5K \\
      --testsets DIS-VD
Outputs default to this repo's own e_results/ (self-contained; override with
--output_log / --output_csv). Paths are derived from __file__, never hardcoded.

Metric design (knn-max, multi-part robust). Per FP pixel: nn_sim = max cosine to
ANY GT patch in frozen DINOv3-L space (a single mean-GT anchor underestimates GT
self-similarity from ~0.985 to ~0.747 and mis-flags FP near a minority part).

Columns per (method, testset):
  FP_nnsim↓ : PRIMARY, threshold-free. Mean over FP of nn_sim. Lower = FP sits
              farther from GT semantics = more leakage. Robust across GT sizes.
  FP_p05↓   : 5% quantile of FP nn_sim (the worst-leaking FP tail).
  absLeak↓  : mean count of FP patches with nn_sim < leak_threshold (default 0.5).
  leak/img‱↓: absLeak normalised by grid size (per 10k grid patches).
  FP_leak%↓ : fraction of FP that leaks (nn_sim < threshold).
  rIMC      : IMC(pred) − IMC(GT); +ve = pred more uniform (possibly under-covered),
              −ve = pred mixes in other semantics. 0 = same consistency.
  mean|FP|  : mean FP patch count per image (feature grid, default 128×128).

leak_threshold=0.5 was calibrated on DIS-VD (GT self-sim ~0.96+ → ~0% GT false-leak,
~10% clearly-unrelated background flagged). The continuous FP_nnsim is the headline
metric; thresholded counts are auxiliary because DINOv3 cosine has no clean valley.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import prettytable as pt

# Import master's backbone builder for exact training-time feature parity.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent          # BiRefNet2/ — keep outputs inside the repo
_MASTER_DIR = _THIS_DIR.parent
if str(_MASTER_DIR) not in sys.path:
    sys.path.insert(0, str(_MASTER_DIR))

from models.backbones.build_backbone import build_backbone  # noqa: E402
from configs.config import config  # noqa: E402

# ImageNet stats — match dataset.py:47 and 191 exactly.
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Which backbone feature index to use. SCF training uses x2 (index 1 in the
# 4-tuple returned by the backbone, i.e. block 11 for DINOv3-L @ out_indices
# (5, 11, 17, 23)). Keeping this aligned guarantees the evaluation space is
# identical to the SCF training signal.
_FEAT_IDX = 1


def load_backbone(bb_name, device):
    """Load frozen backbone via master's build_backbone.

    Master handles timm model construction + pretrained weights path under
    config.bb_weights. Weights are mandatory here — we cannot evaluate
    semantic leakage against an uninitialised feature space.
    """
    bb = build_backbone(bb_name, pretrained=True)
    bb = bb.to(device).eval()
    for p in bb.parameters():
        p.requires_grad = False
    return bb


def preprocess_image(path, size):
    img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    return (t - _MEAN) / _STD


def load_mask(path, size):
    m = Image.open(path).convert('L').resize((size, size), Image.NEAREST)
    return torch.from_numpy(np.asarray(m, dtype=np.float32) / 255.0)


@torch.no_grad()
def extract_feature(bb, img_tensor, feat_size, device):
    """Forward once; return x2 feature L2-normalised along channels and
    resampled to (feat_size, feat_size)."""
    feats = bb(img_tensor.to(device))
    feat = feats[_FEAT_IDX]  # (1, C, Hf, Wf)
    if feat.shape[-1] != feat_size or feat.shape[-2] != feat_size:
        feat = F.interpolate(feat, size=(feat_size, feat_size),
                             mode='bilinear', align_corners=True)
    return F.normalize(feat, dim=1).squeeze(0)  # (C, Hf, Wf) on device (knn matmul stays on GPU)


def compute_leakage_metrics(feat_chw, gt_hw, pred_hw, leak_threshold):
    """knn-max semantic leakage. feat_chw: (C, H, W) on device, L2-normalized along C.

    Per FP pixel, nn_sim = max cosine to ANY GT patch (multi-part robust — unlike a
    single mean-GT anchor, which underestimates GT self-similarity ~0.985 -> ~0.747 and
    mis-flags FP near a minority part). The PRIMARY metric is the threshold-free continuous
    FP_nnsim (mean over FP; lower = more leak). leak_threshold (default 0.5, calibrated on
    DIS-VD where GT self-sim is ~0.96+, giving ~0% GT false-leak and ~10% clearly-unrelated
    background flagged) only drives the auxiliary integer leak COUNTS.
    """
    dev = feat_chw.device
    C = feat_chw.shape[0]
    feat = feat_chw.reshape(C, -1)                          # (C, N)
    gt = (gt_hw.reshape(-1).to(dev) > 0.5)
    pred = (pred_hw.reshape(-1).to(dev) > 0.5)
    fp = pred & (~gt)
    fn = gt & (~pred)

    if gt.sum() < 2:
        return None  # degenerate — no GT foreground

    n_grid = gt.numel()
    gt_feats = feat[:, gt]                                  # (C, K_gt)
    n_fp = int(fp.sum().item())

    if n_fp > 0:
        nn_sim = (feat[:, fp].t() @ gt_feats).max(dim=1).values  # (n_fp,) per-FP nearest-GT cos
        fp_nnsim = nn_sim.mean().item()                          # continuous core (lower = leak)
        fp_nnsim_p05 = torch.quantile(nn_sim.float(), 0.05).item()  # worst-FP tail
        abs_leak = int((nn_sim < leak_threshold).sum().item())
        fp_leak_ratio = abs_leak / n_fp
    else:
        fp_nnsim = float('nan')
        fp_nnsim_p05 = float('nan')
        abs_leak = 0
        fp_leak_ratio = 0.0
    leak_per_img_permil = abs_leak / n_grid * 1e4

    def _imc(bool_mask):
        if bool_mask.sum() < 2:
            return float('nan')
        fm = feat[:, bool_mask]
        mu = F.normalize(fm.mean(dim=1), dim=0)
        return (fm.t() @ mu).mean().item()

    imc_pred = _imc(pred)
    imc_gt = _imc(gt)
    rimc = (imc_pred - imc_gt) if not (np.isnan(imc_pred) or np.isnan(imc_gt)) else float('nan')

    return {
        'fp_nnsim': fp_nnsim,
        'fp_nnsim_p05': fp_nnsim_p05,
        'abs_leak': abs_leak,
        'leak_per_img_permil': leak_per_img_permil,
        'fp_leak_ratio': fp_leak_ratio,
        'fp_count': n_fp,
        'gt_count': int(gt.sum().item()),
        'pred_count': int(pred.sum().item()),
        'imc_pred': imc_pred,
        'imc_gt': imc_gt,
        'rimc': rimc,
        'fn_count': int(fn.sum().item()),
    }


def discover_methods(cell_dirs, testsets, epoch):
    """Find all <cell>/e_preds/<method>--epoch_{epoch}/<testset>/ dirs.
    Returns list of (method_name, pred_root_dir) sorted by method name."""
    out = []
    for cell in cell_dirs:
        e_preds = os.path.join(cell, 'e_preds')
        if not os.path.isdir(e_preds):
            print(f'  [skip] no e_preds under {cell}')
            continue
        pat = f'*--epoch_{epoch}'
        for d in sorted(glob(os.path.join(e_preds, pat))):
            if not os.path.isdir(d):
                continue
            if not any(os.path.isdir(os.path.join(d, ts)) for ts in testsets):
                continue
            method = os.path.basename(d).rsplit('--epoch_', 1)[0]
            out.append((method, d))
    # de-dup by method name, prefer first-seen
    seen = set()
    uniq = []
    for m, d in out:
        if m in seen:
            continue
        seen.add(m)
        uniq.append((m, d))
    return sorted(uniq, key=lambda x: x[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', nargs='*', default=[],
                    help='cell dirs; each must contain e_preds/<method>--epoch_N/<testset>/*.png')
    ap.add_argument('--pred_dirs', nargs='*', default=[],
                    help='pre-existing prediction roots in NAME=PATH form, where PATH '
                         'directly contains <testset>/*.png (e.g. BiRefNet-590=../preds-...)')
    ap.add_argument('--gt_root', required=True,
                    help='GT dataset root containing <testset>/{im,gt}/')
    ap.add_argument('--testsets', nargs='+',
                    default=['DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4', 'DIS-VD'])
    ap.add_argument('--epoch', type=int, default=50)
    ap.add_argument('--bb_name', default=None,
                    help='backbone name; defaults to config.bb (what training used)')
    ap.add_argument('--image_size', type=int, default=1024)
    ap.add_argument('--feature_size', type=int, default=128,
                    help='grid for mask-feature alignment; DINOv3-L native is 64 @1024, '
                         'interpolated up to 128 so thin/multi-part objects keep enough patches')
    ap.add_argument('--leak_threshold', type=float, default=0.5,
                    help='nn_sim below this counts an FP patch as leaked (calibrated on DIS-VD; '
                         'only drives the auxiliary counts — FP_nnsim is threshold-free)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--output_log',
                    default=str(_REPO_ROOT / 'e_results' / 'semantic_leakage.log'))
    ap.add_argument('--output_csv',
                    default=str(_REPO_ROOT / 'e_results' / 'semantic_leakage_per_image.csv'))
    ap.add_argument('--top_worst', type=int, default=10,
                    help='save top-N worst-leakage images per (method, testset)')
    ap.add_argument('--limit_imgs', type=int, default=None,
                    help='for sanity checks; limit per-testset image count')
    args = ap.parse_args()

    bb_name = args.bb_name or config.bb
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device      : {device}')
    print(f'Backbone    : {bb_name}  (feature index {_FEAT_IDX})')
    print(f'Image size  : {args.image_size}x{args.image_size}')
    print(f'Feature size: {args.feature_size}x{args.feature_size}')
    print(f'leak_threshold: {args.leak_threshold}')

    methods = discover_methods(args.cells, args.testsets, args.epoch) if args.cells else []

    # Direct mode: --pred_dirs NAME=PATH — PATH already contains <testset>/*.png
    for spec in args.pred_dirs:
        if '=' not in spec:
            sys.exit(f'--pred_dirs entry must be NAME=PATH, got: {spec!r}')
        name, path = spec.split('=', 1)
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(path):
            sys.exit(f'--pred_dirs path does not exist: {path}')
        if not any(os.path.isdir(os.path.join(path, ts)) for ts in args.testsets):
            sys.exit(f'--pred_dirs {name}: no testset subdir under {path}')
        methods.append((name, path))

    if not methods:
        print('No prediction sources provided. Use --cells and/or --pred_dirs.')
        sys.exit(1)
    # de-dup by name, preserve order
    seen, uniq = set(), []
    for n, p in methods:
        if n in seen:
            continue
        seen.add(n)
        uniq.append((n, p))
    methods = uniq
    print(f'\nDiscovered {len(methods)} methods:')
    for m, d in methods:
        print(f'  {m:45s}  <- {d}')

    print('\nLoading backbone...')
    bb = load_backbone(bb_name, device)

    results = defaultdict(list)            # (method, testset) -> list[dict]
    per_image_rows = []                    # flat list of row dicts for CSV

    for testset in args.testsets:
        gt_dir = os.path.join(args.gt_root, testset, 'gt')
        im_dir = os.path.join(args.gt_root, testset, 'im')
        if not os.path.isdir(gt_dir):
            print(f'\n[skip] {testset}: no {gt_dir}')
            continue
        gt_paths = sorted(glob(os.path.join(gt_dir, '*')))
        if args.limit_imgs:
            gt_paths = gt_paths[:args.limit_imgs]
        n_img = len(gt_paths)
        print(f'\n=== {testset}: {n_img} images x {len(methods)} methods ===')

        for img_idx, gt_path in enumerate(gt_paths):
            stem = Path(gt_path).stem
            im_cand = glob(os.path.join(im_dir, stem + '.*'))
            if not im_cand:
                continue
            im_path = im_cand[0]

            img_t = preprocess_image(im_path, args.image_size)
            feat = extract_feature(bb, img_t, args.feature_size, device)

            gt_t = load_mask(gt_path, args.feature_size)
            if (gt_t > 0.5).sum() < 2:
                continue

            for method, pred_dir in methods:
                pred_path = os.path.join(pred_dir, testset, stem + '.png')
                if not os.path.isfile(pred_path):
                    continue
                pred_t = load_mask(pred_path, args.feature_size)

                m = compute_leakage_metrics(feat, gt_t, pred_t,
                                            leak_threshold=args.leak_threshold)
                if m is None:
                    continue
                results[(method, testset)].append(m)
                per_image_rows.append({
                    'testset': testset, 'method': method, 'image': stem, **m,
                })

            if (img_idx + 1) % 50 == 0 or (img_idx + 1) == n_img:
                print(f'  [{testset}] {img_idx+1}/{n_img}')

    # -------- aggregate + report ----------------------------------
    field_names = ['Method', 'Testset', '#Img', 'FP_nnsim↓', 'FP_p05↓',
                   'absLeak↓', 'leak/img‱↓', 'FP_leak%↓', 'rIMC', 'mean|FP|']
    tb = pt.PrettyTable()
    tb.vertical_char = '&'
    tb.field_names = field_names
    tb.min_width['Method'] = max(len(m) for m, _ in methods) + 2

    def _nanmean(ms, key):
        vals = [m[key] for m in ms if not (isinstance(m[key], float) and np.isnan(m[key]))]
        return float(np.mean(vals)) if vals else float('nan')

    for (method, testset) in sorted(results.keys()):
        ms = results[(method, testset)]
        n = len(ms)
        fp_nnsim = _nanmean(ms, 'fp_nnsim')
        fp_p05 = _nanmean(ms, 'fp_nnsim_p05')
        abs_leak = _nanmean(ms, 'abs_leak')
        leak_img = _nanmean(ms, 'leak_per_img_permil')
        fp_leak = _nanmean(ms, 'fp_leak_ratio') * 100
        rimc = _nanmean(ms, 'rimc')
        mean_fp = _nanmean(ms, 'fp_count')
        tb.add_row([method, testset, n, f'{fp_nnsim:.3f}', f'{fp_p05:.3f}',
                    f'{abs_leak:.1f}', f'{leak_img:.1f}', f'{fp_leak:.1f}%',
                    f'{rimc:+.4f}', f'{mean_fp:.0f}'])

    out_log = args.output_log
    os.makedirs(os.path.dirname(out_log) or '.', exist_ok=True)
    with open(out_log, 'w') as f:
        f.write(str(tb) + '\n')
    print('\n' + str(tb))
    print(f'\nTable  : {out_log}')

    if args.output_csv and per_image_rows:
        out_csv = args.output_csv
        os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
            w.writeheader()
            for r in per_image_rows:
                w.writerow(r)
        print(f'Per-img: {out_csv}')

        if args.top_worst > 0:
            worst_csv = out_csv.replace('.csv', '_worst.csv')
            grouped = defaultdict(list)
            for r in per_image_rows:
                grouped[(r['method'], r['testset'])].append(r)
            worst_rows = []
            for key, rows in grouped.items():
                rows.sort(key=lambda r: -r['fp_leak_ratio'])
                worst_rows.extend(rows[:args.top_worst])
            if worst_rows:
                with open(worst_csv, 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(worst_rows[0].keys()))
                    w.writeheader()
                    for r in worst_rows:
                        w.writerow(r)
                print(f'Worst  : {worst_csv}')


if __name__ == '__main__':
    main()
