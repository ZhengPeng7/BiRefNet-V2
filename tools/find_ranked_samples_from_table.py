#!/usr/bin/env python3
"""Pick comparison samples from the persisted per-sample metric tables.

Reads scores from {scores_dir}/{TASK}/{metric}__{testset}.csv (built by
build_per_sample_metrics.py). Never recomputes — if a (method, metric, testset)
is missing in the tables, this script errors with an actionable message.

Two ways to declare desired method ordering:

  (A) --methods M1,M2,M3
        Strict monotonic (M1 better than M2 better than M3) with required
        relative gap >= --gap_pct between M1 and M2.

  (B) --ranking "L >> A ~= B > C > D > E"
        Mixed-strength ranking. Symbols (semantic, not arithmetic — auto
        flipped for lower-is-better metrics like MAE/MSE):
          >>   left is strongly better : adv_rel >= +strong_gap_pct
          >    left is at least roughly tied or slightly better : adv_rel >= -soft_tol_pct
          ~>   alias of >
          ~=   left and right are approximately equal : |adv_rel| <= soft_tol_pct
        Where adv_rel = (advantage of left over right) / max(|s_right|, eps),
        with "advantage" auto-signed by metric direction.
        Additional hard rule: the leader (first method) must beat EVERY other
        method by >= strong_gap_pct (not just its right neighbour).
        Sort key: leader's adv_rel vs second-best (auto-direction).

Modes:
  Default (per-testset): top-K samples chosen independently in each testset.
  --global_top_k N: pool all testsets, take the global top-N by sort key.
"""
import os
import re
import sys
import argparse
import csv
import shutil

import cv2
import numpy as np
import prettytable as pt

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_HIGHER_IS_BETTER = {'maxFm', 'meanFm', 'adpFm', 'wFm', 'Sm', 'maxEm', 'meanEm', 'adpEm'}
_KNOWN_METRICS = _HIGHER_IS_BETTER | {'MAE', 'MSE'}

# Order matters: longer tokens before shorter ones, so '>>' wins over '>'.
_RANKING_OP_RE = re.compile(r'(>>|~>|~=|>)')
_VALID_OPS = {'>>', '~>', '~=', '>'}


def _csv_path(scores_dir, task, metric, testset):
    return os.path.join(scores_dir, task, f'{metric}__{testset}.csv')


def _read_table(path):
    """Return (methods_in_order, dict[sample] -> dict[method] -> float|None)."""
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
            stem = r[0]
            scores = {}
            for i, m in enumerate(methods):
                v = r[i + 1] if i + 1 < len(r) else ''
                try:
                    scores[m] = float(v) if v != '' else None
                except ValueError:
                    scores[m] = None
            rows[stem] = scores
    return methods, rows


def parse_ranking(spec):
    """Parse 'A >> B ~= C > D' into (methods, ops) where len(ops) == len(methods)-1.
    Returns ([A,B,C,D], ['>>','~=','>'])."""
    parts = [p.strip() for p in _RANKING_OP_RE.split(spec) if p.strip()]
    if not parts:
        raise ValueError(f'Empty ranking spec: {spec!r}')
    methods, ops = [], []
    expecting_method = True
    for p in parts:
        if expecting_method:
            if p in _VALID_OPS:
                raise ValueError(f'Expected method name but got operator {p!r} in {spec!r}')
            methods.append(p)
        else:
            if p not in _VALID_OPS:
                raise ValueError(f'Expected operator but got {p!r} in {spec!r}')
            ops.append(p)
        expecting_method = not expecting_method
    if expecting_method:
        # Last token was operator; we'd need another method next
        raise ValueError(f'Ranking spec ends with operator: {spec!r}')
    if len(methods) < 2:
        raise ValueError(f'Need >= 2 methods in ranking spec: {spec!r}')
    return methods, ops


def _adv_rel(s_left, s_right, higher_better):
    """Relative advantage of left over right. Positive => left is better.
    Auto-direction by metric: for lower-better, "advantage" is being smaller."""
    if higher_better:
        return (s_left - s_right) / max(abs(s_right), 1e-8)
    return (s_right - s_left) / max(abs(s_right), 1e-8)


def _check_pair(s_left, s_right, op, higher_better, strong, soft):
    rel = _adv_rel(s_left, s_right, higher_better)
    if op == '>>':
        return rel >= strong
    if op in ('>', '~>'):
        return rel >= -soft
    if op == '~=':
        return abs(rel) <= soft
    raise ValueError(f'Unknown op: {op}')


def _second_best(scores, leader_idx, higher_better):
    """Best score among non-leader methods. Auto-direction."""
    others = [s for i, s in enumerate(scores) if i != leader_idx]
    return max(others) if higher_better else min(others)


def _leader_meets_quality(leader, higher_better, threshold):
    """True iff leader's absolute score reaches the quality bar (auto-direction)."""
    if threshold is None:
        return True
    return leader >= threshold if higher_better else leader <= threshold


def _filter_ranking(rows, methods, ops, higher_better, strong, soft,
                    leader_global=True, leader_min_quality=None):
    """Yield (stem, scores_in_method_order, sort_key) for rows passing constraints.

    sort_key = leader's adv_rel vs second-best (always positive when leader wins).
    leader_global=True adds: leader must beat EVERY other method by >= strong.
    leader_min_quality: optional absolute threshold the leader must clear.
    """
    out = []
    for stem, per_method in rows.items():
        scores = [per_method.get(m) for m in methods]
        if any(s is None for s in scores):
            continue
        if not _leader_meets_quality(scores[0], higher_better, leader_min_quality):
            continue
        ok = True
        for i, op in enumerate(ops):
            if not _check_pair(scores[i], scores[i + 1], op, higher_better, strong, soft):
                ok = False
                break
        if not ok:
            continue
        if leader_global:
            leader = scores[0]
            for i in range(1, len(scores)):
                if _adv_rel(leader, scores[i], higher_better) < strong:
                    ok = False
                    break
            if not ok:
                continue
        sb = _second_best(scores, 0, higher_better)
        sort_key = _adv_rel(scores[0], sb, higher_better)
        out.append((stem, scores, sort_key))
    return out


def _filter_methods(rows, methods, higher_better, gap_threshold,
                    leader_min_quality=None, leader_vs_all=False):
    """--methods mode.

    Default: strict monotonic across methods + leader-vs-2nd gap >= gap_threshold.
    leader_vs_all=True: skip monotonic; require leader to beat EVERY other method
                       by >= gap_threshold; sort key = leader vs best-other gap.
    leader_min_quality: optional absolute threshold the leader must clear.
    """
    out = []
    for stem, per_method in rows.items():
        scores = [per_method.get(m) for m in methods]
        if any(s is None for s in scores):
            continue
        if not _leader_meets_quality(scores[0], higher_better, leader_min_quality):
            continue
        if leader_vs_all:
            leader = scores[0]
            ok = all(_adv_rel(leader, s, higher_better) >= gap_threshold for s in scores[1:])
            if not ok:
                continue
            sb = _second_best(scores, 0, higher_better)
            sort_key = _adv_rel(leader, sb, higher_better)
            out.append((stem, scores, sort_key))
        else:
            # Strict monotonic
            if higher_better:
                if not all(scores[i] > scores[i + 1] for i in range(len(scores) - 1)):
                    continue
            else:
                if not all(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
                    continue
            gap = _adv_rel(scores[0], scores[1], higher_better)
            if gap < gap_threshold:
                continue
            out.append((stem, scores, gap))
    return out


def _find_image(task_root, testset, stem):
    for ext in ('.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG'):
        p = os.path.join(task_root, testset, 'im', stem + ext)
        if os.path.exists(p):
            return p
    return None


def _make_concat(tiles, labels, tile_h=512, label_h=48, gap=4):
    imgs = []
    for t in tiles:
        if t.ndim == 2:
            t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        scale = tile_h / t.shape[0]
        w = max(1, int(round(t.shape[1] * scale)))
        imgs.append(cv2.resize(t, (w, tile_h), interpolation=cv2.INTER_AREA))

    cols = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for img, label in zip(imgs, labels):
        strip = np.full((label_h, img.shape[1], 3), 255, np.uint8)
        scale = 0.4
        for s in (1.0, 0.85, 0.7, 0.55, 0.45):
            (tw, _), _ = cv2.getTextSize(label, font, s, 2)
            if tw <= img.shape[1] - 8:
                scale = s
                break
        (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
        x = max(2, (img.shape[1] - tw) // 2)
        y = (label_h + th) // 2 - 2
        cv2.putText(strip, label, (x, y), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cols.append(np.vstack([img, strip]))

    sep = np.full((tile_h + label_h, gap, 3), 255, np.uint8)
    out = cols[0]
    for c in cols[1:]:
        out = np.hstack([out, sep, c])
    return out


def _format_score(s):
    if s is None:
        return 'NaN'
    if s > 1:
        return f'{s:.4f}'
    if 0 <= s < 0.01:
        return '.' + format(s, '.5f').split('.')[-1]
    return '.' + format(s, '.3f').split('.')[-1]


def _save_sample(out_root, file_stem, src_stem, testset,
                 task_root, methods, pred_root, task):
    ind_dir = os.path.join(out_root, 'individual', file_stem)
    os.makedirs(ind_dir, exist_ok=True)

    im_path = _find_image(task_root, testset, src_stem)
    if im_path is not None:
        shutil.copy2(im_path, os.path.join(ind_dir, 'im' + os.path.splitext(im_path)[1]))
    gt_path = os.path.join(task_root, testset, 'gt', src_stem + '.png')
    shutil.copy2(gt_path, os.path.join(ind_dir, 'gt.png'))
    pred_paths = []
    for m in methods:
        pp = os.path.join(pred_root, task, m, testset, src_stem + '.png')
        shutil.copy2(pp, os.path.join(ind_dir, f'{m}.png'))
        pred_paths.append(pp)

    tiles, labels = [], []
    if im_path is not None:
        tiles.append(cv2.imread(im_path, cv2.IMREAD_COLOR))
        labels.append('Image')
    tiles.append(cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE))
    labels.append('GT')
    for m, pp in zip(methods, pred_paths):
        tiles.append(cv2.imread(pp, cv2.IMREAD_GRAYSCALE))
        labels.append(m)

    cat_dir = os.path.join(out_root, 'concat')
    os.makedirs(cat_dir, exist_ok=True)
    cv2.imwrite(os.path.join(cat_dir, file_stem + '.png'),
                _make_concat(tiles, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument('--methods',
                     help='Strict-monotonic mode: comma-separated methods, ordered best→worst.')
    grp.add_argument('--ranking',
                     help='Ranking-spec mode, e.g. "L >> A ~= B > C > D > E".')
    parser.add_argument('--metric', default='maxFm')
    parser.add_argument('--task', default='DIS5K')
    parser.add_argument('--testsets', default='DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4',
                        help='Comma- or +-separated list')
    parser.add_argument('--top_k', type=int, default=50,
                        help='Top-K samples GLOBALLY across all testsets in the task (pooled, '
                             'sorted by gap descending). Files still organized into per-testset subdirs.')

    # --methods mode threshold
    parser.add_argument('--gap_pct', type=float, default=3.0,
                        help='[--methods mode] Required relative %% gap between methods[0] and methods[1].')

    # --ranking mode thresholds
    parser.add_argument('--strong_gap_pct', type=float, default=3.0,
                        help='[--ranking mode] %% threshold for ">>" and the leader-vs-all hard rule.')
    parser.add_argument('--soft_tol_pct', type=float, default=1.0,
                        help='[--ranking mode] tolerance %% for ">", "~>", "~=".')
    parser.add_argument('--no_leader_hard_rule', action='store_true',
                        help='[--ranking mode] disable the leader-must-beat-all-others-by-strong_gap_pct rule.')
    parser.add_argument('--leader_min_quality', type=float, default=None,
                        help='Absolute quality bar the leader must clear. Auto-direction by metric '
                             '(higher-better => leader >= X; lower-better => leader <= X). '
                             'Default: not enforced.')
    parser.add_argument('--leader_vs_all', action='store_true',
                        help='[--methods mode] Skip strict monotonic; only require methods[0] to '
                             'beat EVERY other method by >= --gap_pct. Other methods may rank in any order.')

    parser.add_argument('--pred_root', default=os.path.join(_REPO_ROOT, 'predictions'))
    parser.add_argument('--gt_root', default='/workspace/datasets/others/dis')
    parser.add_argument('--scores_dir',
                        default=os.path.join(_REPO_ROOT, 'BiRefNet2', 'tools', 'vis_res', 'per_sample_metrics'))
    parser.add_argument('--save_dir',
                        default=os.path.join(_REPO_ROOT, 'BiRefNet2', 'tools', 'vis_res', 'ranked_samples'),
                        help='Root for ranked-sample outputs (a run-named subdir is created).')
    parser.add_argument('--run_name', default=None,
                        help='Subdirectory name. Default auto-generated.')
    args = parser.parse_args()

    testsets = [t.strip() for t in args.testsets.replace('+', ',').split(',') if t.strip()]
    if args.metric not in _KNOWN_METRICS:
        sys.exit(f'Unknown metric: {args.metric}. Supported: {sorted(_KNOWN_METRICS)}')
    higher_better = args.metric in _HIGHER_IS_BETTER

    if args.ranking is not None:
        try:
            methods, ops = parse_ranking(args.ranking)
        except ValueError as e:
            sys.exit(f'Bad --ranking: {e}')
        mode = 'ranking'
    else:
        methods = [m.strip() for m in args.methods.split(',') if m.strip()]
        ops = None
        if len(methods) < 2:
            sys.exit('Need at least 2 methods.')
        mode = 'methods'

    strong = args.strong_gap_pct / 100.0
    soft = args.soft_tol_pct / 100.0
    gap_threshold = args.gap_pct / 100.0

    # Validate scores tables exist & contain all requested methods
    loaded = {}
    missing = []
    for ts in testsets:
        path = _csv_path(args.scores_dir, args.task, args.metric, ts)
        if not os.path.exists(path):
            missing.append(f'  {path}  (file not built)')
            continue
        existing_methods, rows = _read_table(path)
        absent = [m for m in methods if m not in existing_methods]
        if absent:
            missing.append(f'  {path}  (missing columns: {absent})')
            continue
        loaded[ts] = rows
    if missing:
        print('Cannot proceed — score table(s) incomplete:', file=sys.stderr)
        for line in missing:
            print(line, file=sys.stderr)
        print('\nBuild them first, e.g.:', file=sys.stderr)
        print(f'  python tools/build_per_sample_metrics.py \\\n'
              f'      --methods {",".join(methods)} \\\n'
              f'      --task {args.task} \\\n'
              f'      --testsets {",".join(testsets)} \\\n'
              f'      --metrics {args.metric}', file=sys.stderr)
        sys.exit(2)

    if args.run_name is None:
        if mode == 'ranking':
            tag_lead = f'gap{args.strong_gap_pct:g}_tol{args.soft_tol_pct:g}'
        else:
            tag_lead = f'gap{args.gap_pct:g}pct'
        if args.leader_min_quality is not None:
            tag_lead += f'_lq{args.leader_min_quality:g}'
        suffix = f'top{args.top_k}'
        mode_tag = mode + ('-leader_vs_all' if (mode == 'methods' and args.leader_vs_all) else '')
        args.run_name = f'{mode_tag}_{tag_lead}_{suffix}'
    save_dir = os.path.join(args.save_dir, args.metric, args.run_name)
    os.makedirs(save_dir, exist_ok=True)

    leader_hard = (mode == 'ranking') and (not args.no_leader_hard_rule)

    if mode == 'ranking':
        ordering_str = ' '.join(
            x for pair in zip(methods, ops + ['']) for x in pair if x
        )
    elif args.leader_vs_all:
        ordering_str = methods[0] + ' >> {' + ', '.join(methods[1:]) + '}  (others unordered)'
    else:
        ordering_str = ' > '.join(methods)

    task_root = os.path.join(args.gt_root, args.task)
    out_lines = [
        f'Ordering: {ordering_str}',
        f'Metric: {args.metric}  (higher_is_better={higher_better})',
    ]
    if mode == 'ranking':
        out_lines.append(
            f'Filter: per-pair constraints (>>:>={args.strong_gap_pct}% | '
            f'>/~>:>=-{args.soft_tol_pct}% | ~=:|.|<= {args.soft_tol_pct}%)'
            + (f'  +  hard rule: leader beats every other method by >= {args.strong_gap_pct}%' if leader_hard else '')
        )
        out_lines.append(f'Sort key: leader vs second-best adv_rel (descending)')
    elif args.leader_vs_all:
        out_lines.append(f'Filter: leader ({methods[0]}) beats EVERY other method by >= {args.gap_pct}%; '
                         'no ordering constraint among others')
        out_lines.append(f'Sort key: leader vs best-other adv_rel (descending)')
    else:
        out_lines.append(f'Filter: strict monotonic AND leader-vs-2nd gap >= {args.gap_pct}%')
    if args.leader_min_quality is not None:
        cmp = '>=' if higher_better else '<='
        out_lines.append(f'Leader quality bar: {methods[0]} ({args.metric}) {cmp} {args.leader_min_quality}')
    out_lines.append(f'Mode: global top-{args.top_k} across {len(testsets)} testset(s) (pooled, sorted by gap)')
    out_lines.append('')

    def _filter_one(rows):
        if mode == 'ranking':
            return _filter_ranking(rows, methods, ops, higher_better, strong, soft,
                                   leader_global=leader_hard,
                                   leader_min_quality=args.leader_min_quality)
        return _filter_methods(rows, methods, higher_better, gap_threshold,
                               leader_min_quality=args.leader_min_quality,
                               leader_vs_all=args.leader_vs_all)

    if mode == 'ranking' or args.leader_vs_all:
        sort_label = f'rel.gap%({methods[0]} vs best-other)'
    else:
        sort_label = f'rel.gap%({methods[0]} vs {methods[1]})'

    # Pool candidates from all testsets, sort by gap, take global top-K
    pool = []
    for ts, rows in loaded.items():
        for stem, scores, key in _filter_one(rows):
            pool.append((ts, stem, scores, key))
    pool.sort(key=lambda x: x[-1], reverse=True)
    pool = pool[:args.top_k]

    out_lines.append(f'==================== global top-{args.top_k} (sorted by gap) ====================')
    if not pool:
        out_lines.extend(['(no qualifying samples)', ''])
        print('No qualifying samples (relax thresholds to widen).')
    else:
        tb = pt.PrettyTable()
        tb.field_names = ['Rank', 'Testset', 'Sample'] + [f'{m} ({args.metric})' for m in methods] + [sort_label]
        tb.align['Testset'] = 'l'
        tb.align['Sample'] = 'l'
        tb.min_width['Sample'] = max(max(len(r[1]) for r in pool), 40)

        # Per-testset histogram (which testsets contributed the top-K)
        from collections import Counter
        hist = Counter(ts for ts, *_ in pool)

        for rank, (ts, stem, scores, key) in enumerate(pool, 1):
            # File output: per-testset subdir
            out_root = os.path.join(save_dir, ts)
            _save_sample(out_root, stem, stem, ts, task_root, methods,
                         args.pred_root, args.task)
            tb.add_row([rank, ts, stem] + [_format_score(s) for s in scores] + [f'{key*100:+.2f}'])

        out_lines.extend([str(tb), ''])
        out_lines.append('Per-testset distribution of the top-K:')
        for ts in testsets:
            out_lines.append(f'  {ts}: {hist.get(ts, 0)}')
        out_lines.append('')

        print(f'Selected {len(pool)} global top samples; per-testset distribution:')
        for ts in testsets:
            print(f'  {ts}: {hist.get(ts, 0)} samples → {os.path.join(save_dir, ts)}')

    table_path = os.path.join(save_dir, 'metric_table.txt')
    with open(table_path, 'w') as f:
        f.write('\n'.join(out_lines))
    print(f'Metric table written to: {table_path}')


if __name__ == '__main__':
    main()
