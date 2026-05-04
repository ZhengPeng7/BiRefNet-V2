#!/usr/bin/env python3
"""Reproduce the curated 'selected_N' subdir under a find_ranked_samples_from_table run.

Reads from the find_ranked_samples_from_table.py output layout:
    {run_dir}/{testset}/individual/{stem}/{im, gt, <method>}.{png,jpg}
    {run_dir}/{testset}/concat/{stem}.png

Writes into {run_dir}/{out_subdir}/ with shape:
    {out_subdir}/{NN_category_name}/{rank_short_name}/{im, gt, <methods>, concat}.png

Edit the SELECTION list below to change which samples / categories / order.
Category names + short names should be filesystem-safe ASCII.
"""
import argparse
import os
import shutil
from pathlib import Path

# (category_dir_name, short_name, testset, stem, rank)
# Category dir names get a '{NN}_' numeric prefix when written so they sort.
SELECTION = [
    # 01_fine_structures
    ('fine_structures', 'Watch',      'DIS-TE1', '1#Accessories#8#Watch#7597487858_28ffdd0b24_o',         7),
    ('fine_structures', 'Scale',      'DIS-TE2', '21#Tool#8#Scale#3816818196_8a21732fd5_o',               11),
    ('fine_structures', 'Racket',     'DIS-VD',  '20#Sports#8#Racket#7761542788_cc01c72c0d_o',            15),
    # 02_hollow_lattice
    ('hollow_lattice',  'LaundryRack','DIS-TE4', '11#Furniture#14#LaundryRack#7977411798_f4d34171f0_o',   8),
    ('hollow_lattice',  'Tripod',     'DIS-TE2', '21#Tool#17#Tripod#486954331_744fe77024_o',              10),
    ('hollow_lattice',  'Gate',       'DIS-TE4', '4#Architecture#6#Gate#34633284432_578ffc372b_o',        17),
    # 03_multi_component
    ('multi_component', 'Airplane',   'DIS-TE2', '2#Aircraft#1#Airplane#4861500445_1cecffddc6_o',         5),
    ('multi_component', 'Robot',      'DIS-TE2', '8#Electronics#10#Robot#3093360210_fee54dc5c5_o',        6),
    ('multi_component', 'Eyeglasses', 'DIS-TE1', '1#Accessories#3#Eyeglasses#7845652886_e30395a064_o',    34),
    # 04_semantic_focus
    ('semantic_focus',  'MusicStand', 'DIS-VD',  '16#Music Instrument#3#MusicStand#8099392417_5e6b3b9f1c_o', 1),
    ('semantic_focus',  'Scooter',    'DIS-TE1', '17#Non-motor Vehicle#8#Scooter#41563329055_dc2c5be0a6_o',  2),
    ('semantic_focus',  'Trumpet',    'DIS-TE1', '16#Music Instrument#6#Trumpet#8039331810_3590f22ce1_o',    4),
    # 05_compound_mechanical
    ('compound_mechanical', 'Tricycle',  'DIS-TE4', '17#Non-motor Vehicle#11#Tricycle#4619218787_07711392ba_o', 3),
    ('compound_mechanical', 'Excavator', 'DIS-TE1', '6#Automobile#6#Excavator#5951817065_f05b344d22_o',         20),
    ('compound_mechanical', 'Forklift',  'DIS-TE2', '6#Automobile#7#Forklift#5536983061_35f26fe1bd_o',          28),
]


def _category_order(selection):
    """Stable order: first-occurrence of each category in SELECTION."""
    seen = []
    for cat, *_ in selection:
        if cat not in seen:
            seen.append(cat)
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run_dir', required=True,
                        help='find_ranked_samples_from_table.py output dir '
                             '(e.g. .../ranked_samples/maxFm/methods-leader_vs_all_gap3pct_lq0.95_top50)')
    parser.add_argument('--out_subdir', default='selected_15',
                        help='Subdir under run_dir to write into. Default: selected_15')
    parser.add_argument('--clean', action='store_true',
                        help='Remove the out_subdir first if it exists.')
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise SystemExit(f'run_dir not found: {run_dir}')

    out_dir = run_dir / args.out_subdir
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_order = _category_order(SELECTION)
    cat_to_idx = {c: i + 1 for i, c in enumerate(cat_order)}

    n_done = 0
    for cat, short, ts, stem, rank in SELECTION:
        cat_dir = out_dir / f'{cat_to_idx[cat]:02d}_{cat}'
        sample_dir = cat_dir / f'{rank:02d}_{short}'
        sample_dir.mkdir(parents=True, exist_ok=True)

        src_indiv = run_dir / ts / 'individual' / stem
        src_concat = run_dir / ts / 'concat' / f'{stem}.png'
        if not src_indiv.is_dir():
            print(f'  ✗ missing individual dir: {src_indiv}')
            continue
        if not src_concat.is_file():
            print(f'  ✗ missing concat file: {src_concat}')
            continue

        for f in src_indiv.iterdir():
            shutil.copy2(f, sample_dir / f.name)
        shutil.copy2(src_concat, sample_dir / 'concat.png')
        n_done += 1
        print(f'  ✓ {cat_dir.name}/{sample_dir.name}')

    print(f'\nCopied {n_done}/{len(SELECTION)} samples → {out_dir}')


if __name__ == '__main__':
    main()
