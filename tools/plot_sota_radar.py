#!/usr/bin/env python3
"""SOTA radar plot for the BiRefNet2 TPAMI paper (single-column).

One metric (S_m) on 11 axes (DIS5K + HRSOD + COD), three lines:
    - per-task specialist (DiffDIS / PGNet / ZoomNeXt)
    - BiRefNet (v1)
    - BiRefNet 2 (Ours)

Designed for single-column figure environment in IEEE TPAMI (~3.5" wide);
source figsize is set to the target physical width so LaTeX renders
1:1 with no font shrinkage.

Output: tools/vis_res/sota_radar.{pdf,png}
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ── Mandatory publication rcParams (Times via TeX Gyre Termes + editable PDF text) ──
import glob as _glob
import matplotlib.font_manager as _fm
for _p in _glob.glob('/workspace/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf'):
    _fm.fontManager.addfont(_p)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['TeX Gyre Termes', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'TeX Gyre Termes'
plt.rcParams['mathtext.it'] = 'TeX Gyre Termes:italic'
plt.rcParams['mathtext.bf'] = 'TeX Gyre Termes:bold'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['legend.frameon'] = False


# ── Data ─────────────────────────────────────────────────────────────────────
TESTSETS = [
    # (key, display, task)
    ('DIS-TE1',   'DIS1',     'DIS'),
    ('DIS-TE2',   'DIS2',     'DIS'),
    ('DIS-TE3',   'DIS3',     'DIS'),
    ('DIS-TE4',   'DIS4',     'DIS'),
    ('DIS-VD',    'DIS-VD',   'DIS'),
    ('DAVIS-S',   'DAVIS-S',  'HRSOD'),
    ('HRSOD-TE',  'HRSOD',    'HRSOD'),
    ('UHRSD-TE',  'UHRSD',    'HRSOD'),
    ('CAMO-TE',   'CAMO',     'COD'),
    ('COD10K-TE', 'COD10K',   'COD'),
    ('NC4K',      'NC4K',     'COD'),
]
SPECIALIST = {'DIS': 'DiffDIS', 'HRSOD': 'PGNet', 'COD': 'ZoomNeXt'}

SCORES = {
    # Ours = released canonicals (2026-07): DIS fish_d_2 ep32; HRSOD hrsod_hu ep16 (TR=2,3,
    # matched to the v1/PGNet TR=2,3 rows below); COD cod ep12. Source: final_results-BiRefNet2/.
    'BiRefNet2': {
        'DIS-TE1': 0.927, 'DIS-TE2': 0.940, 'DIS-TE3': 0.942, 'DIS-TE4': 0.933, 'DIS-VD': 0.935,
        'DAVIS-S': 0.980, 'HRSOD-TE': 0.968, 'UHRSD-TE': 0.959,
        'CAMO-TE': 0.925, 'COD10K-TE': 0.934, 'NC4K': 0.928,
    },
    'BiRefNet': {
        'DIS-TE1': 0.885, 'DIS-TE2': 0.900, 'DIS-TE3': 0.919, 'DIS-TE4': 0.900, 'DIS-VD': 0.898,
        'DAVIS-S': 0.976, 'HRSOD-TE': 0.956, 'UHRSD-TE': 0.952,
        'CAMO-TE': 0.904, 'COD10K-TE': 0.913, 'NC4K': 0.914,
    },
    'Specialist': {
        'DIS-TE1': 0.891, 'DIS-TE2': 0.913, 'DIS-TE3': 0.919, 'DIS-TE4': 0.896, 'DIS-VD': 0.904,
        'DAVIS-S': 0.954, 'HRSOD-TE': 0.938, 'UHRSD-TE': 0.935,
        'CAMO-TE': 0.889, 'COD10K-TE': 0.898, 'NC4K': 0.903,
    },
}


# ── Visual tokens (slightly stronger sector backgrounds) ─────────────────────
SECTOR_BG = {
    'DIS':   '#F4D2C8',  # peach
    'HRSOD': '#CFDDED',  # blue
    'COD':   '#D5E4C2',  # green
}
TASK_TXT = {
    'DIS':   '#9C3225',
    'HRSOD': '#234C82',
    'COD':   '#3F6C2A',
}

LINE = {
    'Specialist': dict(color='#8E8E8E', ls='--', marker='o', ms=4.0, lw=1.1, z=3,
                       label='Task specialist (DiffDIS / PGNet / ZoomNeXt)'),
    'BiRefNet':   dict(color='#7884B4', ls='-',  marker='s', ms=4.5, lw=1.4, z=4,
                       label='BiRefNet'),
    'BiRefNet2':  dict(color='#B64342', ls='-',  marker='D', ms=5.5, lw=1.9, z=5,
                       label='BiRefNet 2 (Ours)'),
}


def main():
    here = Path(__file__).parent
    out_dir = here / 'vis_res'
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(TESTSETS)
    spoke = 2 * np.pi / n
    angles = np.arange(n) * spoke
    angles_c = np.concatenate([angles, angles[:1]])

    task_idx = {}
    for i, (_, _, t) in enumerate(TESTSETS):
        task_idx.setdefault(t, []).append(i)

    fig = plt.figure(figsize=(3.5, 3.95))
    ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    r_min, r_max = 0.87, 0.98
    ax.set_ylim(r_min, r_max)

    # ── Sector backgrounds ───────────────────────────────────────────────────
    for task, idxs in task_idx.items():
        start = (idxs[0] - 0.5) * spoke
        end = (idxs[-1] + 0.5) * spoke
        thetas = np.linspace(start, end, 80)
        ax.fill_between(thetas, r_min, r_max,
                        color=SECTOR_BG[task], alpha=0.8, zorder=0)

    # ── Sector dividers ──────────────────────────────────────────────────────
    last = None
    bounds = []
    for i, (_, _, t) in enumerate(TESTSETS):
        if last is not None and t != last:
            bounds.append((i - 0.5) * spoke)
        last = t
    bounds.append(-0.5 * spoke)
    for b in bounds:
        ax.plot([b, b], [r_min, r_max], color='#5D5D5D',
                lw=0.7, alpha=0.55, zorder=2)

    ax.spines['polar'].set_color('#888')
    ax.spines['polar'].set_linewidth(0.7)

    # ── Custom radial reference rings (only .88 / .92 / .96, not 1.00) ──────
    ax.set_yticks([])
    for r in [0.88, 0.92, 0.96]:
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, r),
                color='#B0B0B0', lw=0.4, alpha=0.7, zorder=1)
    ax.grid(False)

    # ── Radial value labels (placed at COD|DIS wrap, away from data) ────────
    rlabel_angle = -0.35 * spoke
    for r, txt in zip([0.88, 0.92, 0.96], ['.88', '.92', '.96']):
        ax.text(rlabel_angle, r, txt, ha='center', va='center',
                fontsize=7.0, color='#333', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.14', facecolor='white',
                          edgecolor='none', alpha=0.92), zorder=6)

    # ── Plot the three lines (specialist → v1 → v2 stacked on top) ──────────
    for name in ['Specialist', 'BiRefNet', 'BiRefNet2']:
        s = LINE[name]
        vals = np.array([SCORES[name][k] for k, _, _ in TESTSETS])
        vals_c = np.concatenate([vals, vals[:1]])
        ax.plot(angles_c, vals_c, color=s['color'], lw=s['lw'], ls=s['ls'],
                marker=s['marker'], markersize=s['ms'],
                markeredgecolor='white', markeredgewidth=0.5,
                label=s['label'], zorder=s['z'])
        if name == 'BiRefNet2':
            ax.fill(angles_c, vals_c, color=s['color'], alpha=0.10, zorder=2.5)

    # ── Inner spoke labels (test set names; 8 pt body tier) ─────────────────
    ax.set_xticks(angles)
    ax.set_xticklabels([d for _, d, _ in TESTSETS], fontsize=8, color='#222')
    ax.tick_params(axis='x', pad=4)

    # ── Title (single line, top) ─────────────────────────────────────────────
    fig.suptitle(
        r'Cross-task generalization $(S_m\uparrow)$',
        fontsize=9.0, fontweight='bold', y=0.99, color='#1A1A1A',
    )

    # ── Legend (3 rows stacked, anchored to figure bottom; 8 pt body tier) ──
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07),
              ncol=1, fontsize=8, handlelength=2.0, handletextpad=0.5,
              labelspacing=0.30, borderaxespad=0.0)

    # Fill the pinned canvas: side margins sized so the 8 pt spoke labels are
    # not clipped; extra bottom room fits the 3-row 8 pt legend.
    plt.subplots_adjust(top=0.905, bottom=0.175, left=0.10, right=0.90)

    # Pin output to figsize: do NOT use bbox_inches='tight'
    for ext in ('pdf', 'png'):
        out = out_dir / f'sota_radar.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')

    plt.close(fig)


if __name__ == '__main__':
    main()
