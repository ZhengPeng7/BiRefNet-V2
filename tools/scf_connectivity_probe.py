#!/usr/bin/env python3
"""SCF connectivity probe — is leakage graph-separable from FG in DINOv3 space?

Tests the load-bearing bet behind every forward affinity-propagation SCF design:
that real DIS leakage FP are graph-DISCONNECTED from confident FG in frozen
DINOv3-L (x2 / block-11) feature space, so a label-propagation / random-walk
layer could suppress them. If leakage is graph-CONNECTED to FG (it leaks because
it looks like FG), the whole forward line is dead and SCF's ceiling stays at
proto's +.004 VD.

Core: label propagation / RWR  pi <- (1-a) r + a D^-1 W pi  over the frozen
affinity W = relu(cos - tau)^p (reimplemented in affinity_W() below). pi_i = reachability of
patch i from the seed set. Mann-Whitney AUC measures how well pi separates two
patch groups. Seeds and evaluated patches never overlap (non-circular).

Two modes (share the RWR core; reuse eval_semantic_leakage feature pipeline):
  gt_seed   (NO predictions, A4500-local pre-filter): seed from a random half of
            GT-FG patches, AUC(pi separates held-out GT-FG vs GT-BG). If even the
            true object cannot be filled from its own core, the forward line is
            dubious before any training.
  pred_seed (needs predictions, H200, definitive): seed from confident-pred-FG
            patches, AUC(pi separates true-FG vs leak-FP). High AUC = leakage is
            disconnected = propagation can suppress it while keeping FG = GREEN.

Example:
  cd BiRefNet2
  # gt_root defaults to config.data_root_dir/config.task (platform-resolved); override only if needed.
  # A4500-local pre-filter (no predictions):
  python tools/scf_connectivity_probe.py --mode gt_seed --testsets DIS-VD \
      --grid 64 --tau 0.5 0.6 0.7 --alpha 0.9 --limit_imgs 60
  # definitive test against existing predictions (NAME=PATH, PATH has <testset>/*.png):
  python tools/scf_connectivity_probe.py --mode pred_seed \
      --pred_dirs proto=../scf_redux/03_proto/e_preds/03_proto--epoch_50 no=../scf_redux/00_no/e_preds/00_no--epoch_50 \
      --testsets DIS-VD --tau 0.5 0.6 0.7
  # validate the AUC machinery itself (no data):
  python tools/scf_connectivity_probe.py --self_test
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np
import torch
import prettytable as pt
from PIL import Image

# Reuse the exact training-time feature pipeline from the sibling tool.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_semantic_leakage as esl  # noqa: E402
from eval_semantic_leakage import load_backbone, preprocess_image, load_mask, extract_feature  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.config import config  # noqa: E402


def affinity_W(feat_cn, tau, p):
    """feat_cn: (C, N) L2-normalized. W = relu(cos - tau)^p, zero diagonal (SCF affinity operator)."""
    cos = feat_cn.t() @ feat_cn                       # (N, N)
    W = (cos - tau).clamp(min=0.0)
    if p != 1:
        W = W.pow(p)
    W.fill_diagonal_(0.0)
    return W


def rwr(W, r, alpha, K):
    """Label propagation / RWR: pi <- (1-a) r + a P pi, P = D^-1 W (row-normalized)."""
    D = W.sum(dim=1, keepdim=True).clamp(min=1e-6)
    P = W / D
    pi = r.clone()
    for _ in range(K):
        pi = (1 - alpha) * r + alpha * (P @ pi)
    return pi


def _pi_to_rgb(pi, G):
    """pi (N,) -> (G,G,3) uint8 heatmap (min-max normalized grayscale)."""
    a = pi.reshape(G, G).float().cpu().numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return (np.stack([a, a, a], -1) * 255).astype(np.uint8)


def save_panel(out_dir, stem, im_path, gt_G, pi, G, size=512):
    """Save [input | GT | pi-heatmap] concat for visual sanity (rule-14 intermediate viz)."""
    vis_dir = os.path.join(out_dir, 'vis'); os.makedirs(vis_dir, exist_ok=True)
    inp = Image.open(im_path).convert('RGB').resize((size, size), Image.BILINEAR)
    gt = Image.fromarray((gt_G.reshape(G, G).float().cpu().numpy() * 255).astype(np.uint8)).resize((size, size), Image.NEAREST).convert('RGB')
    hm = Image.fromarray(_pi_to_rgb(pi, G)).resize((size, size), Image.BILINEAR)
    canvas = Image.new('RGB', (size * 3, size))
    for i, p in enumerate((inp, gt, hm)):
        canvas.paste(p, (i * size, 0))
    canvas.save(os.path.join(vis_dir, f'{stem}.png'))


def auc_mw(pos, neg):
    """Mann-Whitney AUC = P(score_pos > score_neg). pos/neg: 1-D tensors."""
    n_pos, n_neg = pos.numel(), neg.numel()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    alls = torch.cat([pos, neg])
    ranks = alls.argsort().argsort().float() + 1.0
    r_pos = ranks[:n_pos].sum()
    return ((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def self_test():
    """Validate the RWR+AUC machinery: a planted disconnected cluster must score
    AUC~1; random features must score AUC~0.5."""
    torch.manual_seed(0)
    G, C = 16, 64
    N = G * G
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # planted: two well-separated clusters (A=seed+pos, B=neg/leak), random within
    ca = torch.randn(C, device=dev); cb = -ca
    lab = (torch.arange(N, device=dev) < N // 2)            # first half = cluster A
    feat = torch.where(lab.unsqueeze(0), ca.unsqueeze(1), cb.unsqueeze(1))
    feat = feat + 0.05 * torch.randn(C, N, device=dev)
    feat = torch.nn.functional.normalize(feat, dim=0)
    W = affinity_W(feat, tau=0.3, p=1)
    idxA = lab.nonzero().flatten()
    seed = idxA[: len(idxA) // 2]
    r = torch.zeros(N, device=dev); r[seed] = 1.0
    pi = rwr(W, r, alpha=0.9, K=30)
    posA = pi[idxA[len(idxA) // 2:]]                        # held-out cluster A
    negB = pi[(~lab).nonzero().flatten()]                  # cluster B
    auc_planted = auc_mw(posA, negB)

    # random: no structure
    featr = torch.nn.functional.normalize(torch.randn(C, N, device=dev), dim=0)
    Wr = affinity_W(featr, tau=0.3, p=1)
    rr = torch.zeros(N, device=dev); rr[:N // 4] = 1.0
    pir = rwr(Wr, rr, alpha=0.9, K=30)
    auc_random = auc_mw(pir[N // 2: 3 * N // 4], pir[3 * N // 4:])

    print(f'[self_test] planted-separable AUC = {auc_planted:.3f}  (expect ~1.0)')
    print(f'[self_test] random-features  AUC = {auc_random:.3f}  (expect ~0.5)')
    ok = auc_planted > 0.9 and 0.35 < auc_random < 0.65
    print(f'[self_test] {"PASS" if ok else "FAIL"}')
    return ok


def parse_pred_dirs(specs, testsets):
    methods = []
    for spec in specs:
        if '=' not in spec:
            sys.exit(f'--pred_dirs entry must be NAME=PATH, got: {spec!r}')
        name, path = spec.split('=', 1)
        path = os.path.abspath(os.path.expanduser(path))
        if not any(os.path.isdir(os.path.join(path, ts)) for ts in testsets):
            sys.exit(f'--pred_dirs {name}: no testset subdir under {path}')
        methods.append((name, path))
    return methods


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self_test', action='store_true', help='validate AUC machinery, no data')
    ap.add_argument('--mode', choices=['gt_seed', 'pred_seed'], default='gt_seed')
    ap.add_argument('--gt_root', default=None,
                    help='GT root containing <testset>/{im,gt}/; default = config.data_root_dir/config.task (platform-resolved)')
    ap.add_argument('--pred_dirs', nargs='*', default=[], help='pred_seed: NAME=PATH, PATH has <testset>/*.png')
    ap.add_argument('--testsets', nargs='+', default=['DIS-VD'])
    ap.add_argument('--bb_name', default=None)
    ap.add_argument('--image_size', type=int, default=1024)
    ap.add_argument('--grid', type=int, default=64, help='affinity grid (64 = DINOv3-L native @1024)')
    ap.add_argument('--feat_idx', type=int, default=1,
                    help='backbone feature index for the affinity graph; DINOv3-L out_indices=(5,11,17,23) '
                         '-> 0/1/2/3 = block 5/11/17/23. Default 1 (block 11 = SCF training feature)')
    ap.add_argument('--tau', type=float, nargs='+', default=[0.5, 0.6, 0.7], help='affinity thresholds to sweep (>=0.5)')
    ap.add_argument('--power', type=float, default=1.0)
    ap.add_argument('--alpha', type=float, default=0.9, help='RWR propagation strength (teleport = 1-alpha)')
    ap.add_argument('--K', type=int, default=30, help='RWR iterations')
    ap.add_argument('--theta_hi', type=float, default=0.9, help='pred_seed: confident-FG seed threshold on sigmoid pred')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0, help='rng for gt_seed FG split')
    ap.add_argument('--limit_imgs', type=int, default=None)
    ap.add_argument('--save_vis', type=int, default=0, help='save [input|GT|pi] panels for the first N images (at the highest tau)')
    ap.add_argument('--out_dir', default='tools/vis_res/scf_probe')
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if self_test() else 1)
    if not args.gt_root:
        args.gt_root = os.path.join(config.data_root_dir, config.task)  # platform-resolved via config
    if args.mode == 'pred_seed' and not args.pred_dirs:
        sys.exit('--pred_dirs required for --mode pred_seed')

    bb_name = args.bb_name or config.bb
    esl._FEAT_IDX = args.feat_idx          # which backbone block feeds the affinity graph
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    G, N = args.grid, args.grid * args.grid
    rng = np.random.default_rng(args.seed)
    print(f'Mode {args.mode} | bb {bb_name} | feat_idx {args.feat_idx} | grid {G} | tau {args.tau} | alpha {args.alpha} K {args.K} | dev {device}')
    print(f'gt_root     : {args.gt_root}')

    methods = parse_pred_dirs(args.pred_dirs, args.testsets) if args.mode == 'pred_seed' else [('gt', None)]
    print('Loading backbone...')
    bb = load_backbone(bb_name, device)

    # key -> list of per-image dicts;  key = f'{tau}' (gt_seed) | f'{method}|{tau}' (pred_seed)
    acc = defaultdict(list)
    rows = []

    for testset in args.testsets:
        gt_dir = os.path.join(args.gt_root, testset, 'gt')
        im_dir = os.path.join(args.gt_root, testset, 'im')
        if not os.path.isdir(gt_dir):
            print(f'[skip] {testset}: no {gt_dir}'); continue
        gt_paths = sorted(glob(os.path.join(gt_dir, '*')))
        if args.limit_imgs:
            gt_paths = gt_paths[:args.limit_imgs]
        print(f'=== {testset}: {len(gt_paths)} images ===')

        for img_idx, gt_path in enumerate(gt_paths):
            stem = Path(gt_path).stem
            im_cand = glob(os.path.join(im_dir, stem + '.*'))
            if not im_cand:
                continue
            feat = extract_feature(bb, preprocess_image(im_cand[0], args.image_size), G, device)  # (C,G,G)
            feat_cn = feat.reshape(feat.shape[0], -1)                                              # (C,N)
            gt_flat = (load_mask(gt_path, G).reshape(-1).to(device) > 0.5)
            if int(gt_flat.sum()) < 4 or int((~gt_flat).sum()) < 4:
                continue

            for tau in args.tau:
                W = affinity_W(feat_cn, tau, args.power)

                if args.mode == 'gt_seed':
                    fg_idx = gt_flat.nonzero().flatten().cpu().numpy()
                    rng.shuffle(fg_idx)
                    half = max(1, len(fg_idx) // 2)
                    seed_idx = fg_idx[:half]
                    eval_fg = torch.zeros(N, dtype=torch.bool, device=device)
                    eval_fg[torch.as_tensor(fg_idx[half:], device=device)] = True
                    r = torch.zeros(N, device=device); r[torch.as_tensor(seed_idx, device=device)] = 1.0
                    pi = rwr(W, r, args.alpha, args.K)
                    pos, neg = pi[eval_fg], pi[~gt_flat]
                    a = auc_mw(pos, neg)
                    rec = {'auc': a, 'gap': (pos.mean() - neg.mean()).item(),
                           'n_fg': int(gt_flat.sum()), 'n_bg': int((~gt_flat).sum())}
                    acc[f'{tau}'].append(rec)
                    rows.append({'testset': testset, 'method': 'gt', 'tau': tau, 'image': stem, **rec})
                    if img_idx < args.save_vis and tau == args.tau[-1]:
                        save_panel(args.out_dir, stem, im_cand[0], gt_flat, pi, G)

                else:  # pred_seed
                    for method, pred_dir in methods:
                        pred_path = os.path.join(pred_dir, testset, stem + '.png')
                        if not os.path.isfile(pred_path):
                            continue
                        pred = load_mask(pred_path, G).reshape(-1).to(device)        # [0,1]
                        seed = pred >= args.theta_hi
                        if int(seed.sum()) < 4:
                            continue
                        leak_fp = (pred > 0.5) & (~gt_flat) & (~seed)
                        true_fg = gt_flat & (~seed)
                        if int(leak_fp.sum()) < 1 or int(true_fg.sum()) < 1:
                            continue
                        r = torch.zeros(N, device=device); r[seed] = 1.0
                        pi = rwr(W, r, args.alpha, args.K)
                        pos, neg = pi[true_fg], pi[leak_fp]                          # FG should outrank leak
                        a = auc_mw(pos, neg)
                        rec = {'auc': a, 'gap': (pos.mean() - neg.mean()).item(),
                               'n_seed': int(seed.sum()), 'n_leak': int(leak_fp.sum()), 'n_truefg': int(true_fg.sum())}
                        acc[f'{method}|{tau}'].append(rec)
                        rows.append({'testset': testset, 'method': method, 'tau': tau, 'image': stem, **rec})
                        if img_idx < args.save_vis and tau == args.tau[-1] and method == methods[0][0]:
                            save_panel(args.out_dir, f'{method}_{stem}', im_cand[0], gt_flat, pi, G)

            if (img_idx + 1) % 50 == 0 or (img_idx + 1) == len(gt_paths):
                print(f'  [{testset}] {img_idx+1}/{len(gt_paths)}')

    # ---- aggregate ----
    tb = pt.PrettyTable()
    tb.field_names = ['Key (method|tau)', '#Img', 'meanAUC', 'medAUC', 'AUC>.7%', 'meanGap']
    for key in sorted(acc.keys()):
        ms = acc[key]
        aucs = np.array([m['auc'] for m in ms if not np.isnan(m['auc'])])
        gaps = np.array([m['gap'] for m in ms])
        if len(aucs) == 0:
            continue
        tb.add_row([key, len(ms), f'{aucs.mean():.3f}', f'{np.median(aucs):.3f}',
                    f'{100*(aucs > 0.7).mean():.0f}%', f'{gaps.mean():+.3f}'])
    print('\n' + str(tb))

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f'probe_{args.mode}.log')
    csv_path = os.path.join(args.out_dir, f'probe_{args.mode}_per_image.csv')
    with open(log_path, 'w') as f:
        f.write(str(tb) + '\n')
    if rows:
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f'\nTable  : {log_path}\nPer-img: {csv_path}')
    print('\nVerdict guide: meanAUC >> 0.5 (say >0.7) = leakage is graph-separable from FG '
          '=> forward propagation line GREEN. meanAUC ~0.5 = features cannot separate '
          'leak from FG => forward line RED, SCF ceiling ~= proto.')


if __name__ == '__main__':
    main()
