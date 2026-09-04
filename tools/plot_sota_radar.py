#!/usr/bin/env python3
"""SOTA radar plot for the BiRefNet2 TPAMI paper (single-column).

One metric (S_m) on 11 axes (DIS5K + HRSOD + COD), three lines:
    - per-task specialist (DiffDIS / PGNet / ZoomNeXt)
    - BiRefNet (v1)
    - BiRefNet-v2 (Ours)

Designed for single-column figure environment in IEEE TPAMI (~3.5" wide);
source figsize is set to the target physical width so LaTeX renders
1:1 with no font shrinkage.

Output: tools/vis_res/sota_radar.{pdf,png}
"""
from pathlib import Path

import matplotlib.patheffects as pe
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
    ('DIS-TE1',   'DIS-TE1',  'DIS'),
    ('DIS-TE2',   'DIS-TE2',  'DIS'),
    ('DIS-TE3',   'DIS-TE3',  'DIS'),
    ('DIS-TE4',   'DIS-TE4',  'DIS'),
    ('DIS-VD',    'DIS-VD',   'DIS'),
    ('DAVIS-S',   'DAVIS-S',  'HRSOD'),
    ('HRSOD-TE',  'HRSOD-TE', 'HRSOD'),
    ('UHRSD-TE',  'UHRSD-TE', 'HRSOD'),
    ('CAMO-TE',   'CAMO-TE',  'COD'),
    ('COD10K-TE', 'COD10K-TE','COD'),
    ('NC4K',      'NC4K',     'COD'),
]
SPECIALIST = {'DIS': 'PDFNet', 'HRSOD': 'PGNet', 'COD': 'ZoomNeXt'}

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
    # Specialist DIS sector = PDFNet (S_m .899/.924/.928/.910/.916 in tab:sota_dis, above
    # DiffDIS on every split); HRSOD = PGNet, COD = ZoomNeXt, both unchanged.
    'Specialist': {
        'DIS-TE1': 0.899, 'DIS-TE2': 0.924, 'DIS-TE3': 0.928, 'DIS-TE4': 0.910, 'DIS-VD': 0.916,
        'DAVIS-S': 0.954, 'HRSOD-TE': 0.938, 'UHRSD-TE': 0.935,
        'CAMO-TE': 0.889, 'COD10K-TE': 0.898, 'NC4K': 0.903,
    },
}


# ── Visual tokens (subtle sector tints + task-coloured spoke labels) ─────────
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
    'Specialist': dict(color='#8E8E8E', ls='--', marker='o', ms=3.8, lw=1.0, z=3,
                       label='Task specialist'),
    'BiRefNet':   dict(color='#7884B4', ls='-',  marker='s', ms=4.2, lw=1.3, z=4,
                       label='BiRefNet'),
    'BiRefNet2':  dict(color='#B64342', ls='-',  marker='D', ms=5.2, lw=1.8, z=5,
                       label='BiRefNet-v2 (Ours)'),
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

    fig = plt.figure(figsize=(3.5, 3.35))
    ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    r_min, r_max = 0.87, 0.98
    ax.set_ylim(r_min, r_max)

    # ── Sector backgrounds (subtle tints) ────────────────────────────────────
    for task, idxs in task_idx.items():
        start = (idxs[0] - 0.5) * spoke
        end = (idxs[-1] + 0.5) * spoke
        thetas = np.linspace(start, end, 80)
        ax.fill_between(thetas, r_min, r_max,
                        color=SECTOR_BG[task], alpha=0.42, zorder=0)

    # ── Sector dividers ──────────────────────────────────────────────────────
    last = None
    bounds = []
    for i, (_, _, t) in enumerate(TESTSETS):
        if last is not None and t != last:
            bounds.append((i - 0.5) * spoke)
        last = t
    bounds.append(-0.5 * spoke)
    for b in bounds:
        ax.plot([b, b], [r_min, r_max], color='#777777',
                lw=0.5, alpha=0.45, zorder=2)

    ax.spines['polar'].set_color('#999')
    ax.spines['polar'].set_linewidth(0.6)

    # ── Custom radial reference rings (only .88 / .92 / .96, not 1.00) ──────
    ax.set_yticks([])
    for r in [0.88, 0.92, 0.96]:
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, r),
                color='#B8B8B8', lw=0.4, alpha=0.7, zorder=1)
    ax.grid(False)

    # ── Radial value labels (placed at COD|DIS wrap, away from data) ────────
    rlabel_angle = -0.35 * spoke
    for r, txt in zip([0.88, 0.92, 0.96], ['.88', '.92', '.96']):
        ax.text(rlabel_angle, r, txt, ha='center', va='center',
                fontsize=7, color='#444444', zorder=6,
                path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])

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

    # ── Spoke labels, colour-coded by task (8 pt body tier) ─────────────────
    ax.set_xticks(angles)
    ax.set_xticklabels([d for _, d, _ in TESTSETS], fontsize=8)
    for lbl, (_, _, task) in zip(ax.get_xticklabels(), TESTSETS):
        lbl.set_color(TASK_TXT[task])
    ax.tick_params(axis='x', pad=3)

    # ── Legend: Ours-first, compact 2x2 grid below the radar ────────────────
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 1, 0]  # BiRefNet2, BiRefNet, Specialist
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc='upper center', bbox_to_anchor=(0.5, -0.105),
              ncol=2, fontsize=8, handlelength=1.7, handletextpad=0.45,
              columnspacing=1.0, labelspacing=0.28, borderaxespad=0.0)

    # Fill the pinned canvas: side margins sized so the 8 pt spoke labels are
    # not clipped; bottom band fits the 2-row 8 pt legend.
    plt.subplots_adjust(top=0.930, bottom=0.185, left=0.075, right=0.925)

    # Pin output to figsize: do NOT use bbox_inches='tight'
    for ext in ('pdf', 'png'):
        out = out_dir / f'sota_radar.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')

    plt.close(fig)


if __name__ == '__main__':
    main()
