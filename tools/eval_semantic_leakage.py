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
      --cells ../SCF_v3/10-noSCF-1 ../SCF_v3/10-noSCF-2 \\
              ../SCF_v3/00_nobias ../SCF_v3/01_laplacian_thresh \\
              ../SCF_v3/03_laplacian_thresh_pow05 \\
              ../SCF_v2/00_baseline_A \\
      --gt_root /workspace/datasets/others/dis/DIS5K \\
      --output_log ../logs/semantic_leakage.log \\
      --output_csv ../logs/semantic_leakage_per_image.csv

Metrics per (method, testset):
  MSL (Mean Semantic Leakage, ↓): fraction of FP pixels whose cos(feat, μ_GT)
       falls below GT's 5% quantile. 0 = FP stays in target semantics; 1 =
       FP all looks unrelated to target.
  leak_FP%: same as MSL but in percent.
  inside_FP%: FP that looks like target (fp_sim ≥ μ_sim_GT − 0.5·σ_sim_GT).
  FPsim: mean cos(feat, μ_GT) over FP pixels.
  rIMC: IMC(pred) − IMC(GT); how much more / less semantically consistent the
        predicted mask is than the GT. 0 = same consistency; positive = pred
        is more uniform (possibly under-covered); negative = pred mixed in
        other semantics.
  mean|FP|: mean FP pixel count per image (at feature grid, 64×64).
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
    m = Image.open(path).convert('L').resize((size, size), Image.BILINEAR)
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
    return F.normalize(feat, dim=1).squeeze(0).cpu()  # (C, Hf, Wf)


def compute_leakage_metrics(feat_chw, gt_hw, pred_hw, tau_quantile):
    """All inputs on CPU float tensors at feature-grid resolution."""
    C, H, W = feat_chw.shape
    feat = feat_chw.reshape(C, -1)  # (C, N)

    gt = (gt_hw.reshape(-1) > 0.5)
    pred = (pred_hw.reshape(-1) > 0.5)
    fp = pred & (~gt)
    fn = gt & (~pred)

    if gt.sum() < 2:
        return None  # degenerate — no GT foreground

    gt_feats = feat[:, gt]                                   # (C, K_gt)
    mu_gt = F.normalize(gt_feats.mean(dim=1), dim=0)         # (C,)

    sim_all = feat.t() @ mu_gt                               # (N,)
    sim_gt = sim_all[gt]
    sim_fp = sim_all[fp]

    tau = torch.quantile(sim_gt, tau_quantile).item()
    gt_mean = sim_gt.mean().item()
    gt_std = sim_gt.std().item() + 1e-8
    inside_cut = gt_mean - 0.5 * gt_std

    if sim_fp.numel() > 0:
        leak = (sim_fp < tau).float().mean().item()
        inside = (sim_fp >= inside_cut).float().mean().item()
        fp_sim = sim_fp.mean().item()
    else:
        leak = 0.0
        inside = 0.0
        fp_sim = float('nan')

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
        'leak_fp_ratio': leak,
        'inside_fp_ratio': inside,
        'fp_mean_sim': fp_sim,
        'fp_count': int(fp.sum().item()),
        'gt_count': int(gt.sum().item()),
        'pred_count': int(pred.sum().item()),
        'imc_pred': imc_pred,
        'imc_gt': imc_gt,
        'rimc': rimc,
        'tau': tau,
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
    ap.add_argument('--feature_size', type=int, default=64,
                    help='grid size for mask-feature alignment (DINOv3-L at 1024 → 64)')
    ap.add_argument('--tau_quantile', type=float, default=0.05)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--output_log', default='../logs/semantic_leakage.log')
    ap.add_argument('--output_csv', default='../logs/semantic_leakage_per_image.csv')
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
    print(f'tau_quantile: {args.tau_quantile}')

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
                                            tau_quantile=args.tau_quantile)
                if m is None:
                    continue
                results[(method, testset)].append(m)
                per_image_rows.append({
                    'testset': testset, 'method': method, 'image': stem, **m,
                })

            if (img_idx + 1) % 50 == 0 or (img_idx + 1) == n_img:
                print(f'  [{testset}] {img_idx+1}/{n_img}')

    # -------- aggregate + report ----------------------------------
    field_names = ['Method', 'Testset', '#Img', 'MSL↓', 'leak_FP%↓',
                   'inside_FP%', 'FPsim', 'rIMC', 'mean|FP|↓']
    tb = pt.PrettyTable()
    tb.vertical_char = '&'
    tb.field_names = field_names
    tb.min_width['Method'] = max(len(m) for m, _ in methods) + 2

    for (method, testset) in sorted(results.keys()):
        ms = results[(method, testset)]
        n = len(ms)
        msl = float(np.mean([m['leak_fp_ratio'] for m in ms]))
        inside = float(np.mean([m['inside_fp_ratio'] for m in ms])) * 100
        fp_sim_vals = [m['fp_mean_sim'] for m in ms if not np.isnan(m['fp_mean_sim'])]
        fp_sim = float(np.mean(fp_sim_vals)) if fp_sim_vals else float('nan')
        rimc_vals = [m['rimc'] for m in ms if not np.isnan(m['rimc'])]
        rimc = float(np.mean(rimc_vals)) if rimc_vals else float('nan')
        mean_fp = float(np.mean([m['fp_count'] for m in ms]))
        tb.add_row([method, testset, n, f'{msl:.4f}',
                    f'{msl*100:.1f}%', f'{inside:.1f}%',
                    f'{fp_sim:.3f}', f'{rimc:+.4f}', f'{mean_fp:.0f}'])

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
                rows.sort(key=lambda r: -r['leak_fp_ratio'])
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
