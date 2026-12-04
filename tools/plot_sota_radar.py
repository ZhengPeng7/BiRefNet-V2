#!/usr/bin/env python3
"""SOTA radar plot for the BiRefNet-V2 TPAMI paper (single-column).

One metric (S_m) on 11 axes (DIS5K + HRSOD + COD), three lines:
    - per-task specialist (PDFNet / PGNet / ZoomNeXt, see SPECIALIST)
    - BiRefNet (v1)
    - BiRefNet-V2 (Ours)

The canvas width is pinned to 0.8 x the IEEE column (2.8 in; the paper includes it at .8 line width)
so LaTeX renders 1:1 with no font shrinkage; the canvas height and the radar size are solved from
measured label extents so every ink margin equals EDGE_PAD. The radius starts at R_MIN, not 0
(the caption discloses it).

Output: <--out-dir>/sota_radar.{pdf,png}; --out-dir defaults to tools/vis_res.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# ── Publication rcParams (Times via TeX Gyre Termes + editable PDF text) ──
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
    # Ours = released checkpoints: DIS ep32; HRSOD ep16 (TR=2,3, matched
    # to the v1/PGNet TR=2,3 rows below); COD ep12.
    'BiRefNet-V2': {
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
    # DiffDIS on every split); HRSOD = PGNet, COD = ZoomNeXt.
    'Specialist': {
        'DIS-TE1': 0.899, 'DIS-TE2': 0.924, 'DIS-TE3': 0.928, 'DIS-TE4': 0.910, 'DIS-VD': 0.916,
        'DAVIS-S': 0.954, 'HRSOD-TE': 0.938, 'UHRSD-TE': 0.935,
        'CAMO-TE': 0.889, 'COD10K-TE': 0.898, 'NC4K': 0.903,
    },
}


# ── Visual tokens ────────────────────────────────────────────────────────────
# Sector hues (yellow / teal / green, named in the caption) stay clear of the method hues.
SECTOR_BG = {
    'DIS':   '#F9F2DF',
    'HRSOD': '#E2F6F5',
    'COD':   '#E9F6E7',
}
TASK_TXT = {
    'DIS':   '#6B5E13',
    'HRSOD': '#006969',
    'COD':   '#306A30',
}

# A 3.36 pt diamond leaves over half of the BiRefNet square visible at DAVIS-S (.980 over .976).
LINE = {
    'Specialist': dict(color='#8E8E8E', ls='--', marker='o', ms=2.66, lw=1.0, z=3,
                       label='Task specialist'),
    'BiRefNet':   dict(color='#7884B4', ls='-',  marker='s', ms=2.94, lw=1.3, z=4,
                       label='BiRefNet'),
    'BiRefNet-V2': dict(color='#B64342', ls='-',  marker='D', ms=3.36, lw=1.8, z=5,
                        label='BiRefNet-V2 (Ours)'),
}

# Radius is truncated at R_MIN; R_MAX leaves the .980 DAVIS-S marker whole inside the rim.
R_MIN, R_MAX = 0.87, 0.99
RINGS = (0.88, 0.92, 0.96)
# Ray (in spokes) of each ring label, every label >= 2 pt from all curves, markers, dividers and spoke labels;
# no single ray clears all three, and .92 shares no clear ray with .88 or .96, so it sits on its own ray.
RING_LABEL_SPOKE = {0.88: 2.3, 0.92: 5.5, 0.96: 0.45}
TITLE_SPOKE = 0.0           # ray (in spokes) of the metric title; at 0 its arrow points straight outward
RING_LABEL_CLEAR = 1.0      # pt of ring left open on each side of a ring label
METRIC_TITLE = '$S_m$ ↑'  # 9 pt base keeps the mathtext subscript above the 6 pt floor
OUTER_LABEL_GAP = 2.0       # pt between the rim and the nearest point of an outer label's box

FIG_W = 2.8                 # in, 0.8 x IEEE \columnwidth (included at width=.8\linewidth)
EDGE_PAD = 1.0              # pt of white between the outermost ink and each canvas edge
LEGEND_GAP = 4.0            # pt between the lowest spoke label and the legend


def ink_margins(fig, dpi=600):
    """Per-side distance (in) from the canvas edge to the first non-white pixel of an Agg render."""
    dpi0 = fig.dpi
    fig.set_dpi(dpi)
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(-1)
    fig.set_dpi(dpi0)
    ys, xs = np.nonzero(a < 250)
    h, w = a.shape
    return dict(l=xs.min() / dpi, r=(w - 1 - xs.max()) / dpi,
                t=ys.min() / dpi, b=(h - 1 - ys.max()) / dpi)


def solve_layout(fig, ax, leg, n_iter=12, n_ink=3):
    """Size the radar, the canvas height and the legend slot so every ink margin equals EDGE_PAD.

    Text/axes boxes drive the inner fit; each outer pass then trims that side's box-to-ink slack.
    Returns the final ink margins (left, right, top, bottom) in pt.
    """
    inch = fig.dpi_scale_trans.inverted()
    gap = LEGEND_GAP / 72
    pad = dict.fromkeys('lrtb', EDGE_PAD / 72)
    side, x0, y0, height, over_b = 0.8 * FIG_W, pad['l'], pad['b'], FIG_W, 0.0

    def place_and_measure():
        fig.set_size_inches(FIG_W, height)
        ax.set_position([x0 / FIG_W, y0 / height, side / FIG_W, side / height])
        leg.set_bbox_to_anchor(((x0 + side / 2) / FIG_W, (y0 - over_b - gap) / height),
                               transform=fig.transFigure)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        return (ax.get_tightbbox(r).transformed(inch), ax.get_window_extent(r).transformed(inch),
                leg.get_window_extent(r).transformed(inch))

    for i in range(n_ink):
        for _ in range(n_iter):
            body, box, lg = place_and_measure()
            over_l, over_r = box.x0 - body.x0, body.x1 - box.x1
            over_b, over_t = box.y0 - body.y0, body.y1 - box.y1
            side = FIG_W - pad['l'] - pad['r'] - over_l - over_r
            x0 = pad['l'] + over_l
            y0 = pad['b'] + lg.height + gap + over_b
            height = y0 + side + over_t + pad['t']
        place_and_measure()
        ink = ink_margins(fig)
        if i < n_ink - 1:
            for k in pad:
                pad[k] += EDGE_PAD / 72 - ink[k]
    place_and_measure()
    return tuple(72 * ink[k] for k in 'lrtb')


def main():
    ap = argparse.ArgumentParser(description='SOTA radar plot (fig:sota_radar).')
    ap.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'vis_res')
    out_dir = ap.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(TESTSETS)
    spoke = 2 * np.pi / n
    angles = np.arange(n) * spoke
    angles_c = np.concatenate([angles, angles[:1]])

    task_idx = {}
    for i, (_, _, t) in enumerate(TESTSETS):
        task_idx.setdefault(t, []).append(i)

    fig = plt.figure(figsize=(FIG_W, FIG_W))
    ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_ylim(R_MIN, R_MAX)

    # ── Sector backgrounds (subtle tints) ────────────────────────────────────
    for task, idxs in task_idx.items():
        start = (idxs[0] - 0.5) * spoke
        end = (idxs[-1] + 0.5) * spoke
        thetas = np.linspace(start, end, 80)
        ax.fill_between(thetas, R_MIN, R_MAX, color=SECTOR_BG[task], zorder=0)

    # ── Sector dividers (from the innermost ring out: the hub holds only its label) ──
    last = None
    bounds = []
    for i, (_, _, t) in enumerate(TESTSETS):
        if last is not None and t != last:
            bounds.append((i - 0.5) * spoke)
        last = t
    bounds.append(-0.5 * spoke)
    for b in bounds:
        ax.plot([b, b], [RINGS[0], R_MAX], color='#777777',
                lw=0.5, alpha=0.45, zorder=2)

    ax.spines['polar'].set_color('#999')
    ax.spines['polar'].set_linewidth(0.6)
    ax.set_yticks([])
    ax.grid(False)

    # ── Radial axis: ring labels; the metric title on its own ray ───────────
    t_ring = {r: RING_LABEL_SPOKE[r] * spoke for r in RINGS}
    t_lbl = TITLE_SPOKE * spoke
    ring_txt = {r: ax.text(t_ring[r], r, f'{r:.2f}'[1:], ha='center', va='center',
                           fontsize=7, color='#444444', zorder=6) for r in RINGS}
    title = ax.text(t_lbl, R_MIN, METRIC_TITLE, ha='center', va='center', fontsize=9,
                    color='#222222', zorder=6)

    # ── Plot the three lines (specialist → v1 → v2 stacked on top) ──────────
    # All markers sit above all curves: a curve never hides another series' marker.
    marker_kw = lambda s: dict(color=s['color'], marker=s['marker'], markersize=s['ms'],
                               markeredgecolor='white', markeredgewidth=0.5)
    for name in ['Specialist', 'BiRefNet', 'BiRefNet-V2']:
        s = LINE[name]
        vals = np.array([SCORES[name][k] for k, _, _ in TESTSETS])
        vals_c = np.concatenate([vals, vals[:1]])
        ax.plot(angles_c, vals_c, color=s['color'], lw=s['lw'], ls=s['ls'], zorder=s['z'])
        ax.plot(angles, vals, ls='None', zorder=5 + s['z'] / 10, **marker_kw(s))
        if name == 'BiRefNet-V2':
            ax.fill(angles_c, vals_c, color=s['color'], alpha=0.10, zorder=2.5)

    # ── Outer labels: task-coloured spoke names (8 pt) ───────────────────────
    # Box centre = rim + OUTER_LABEL_GAP + box half-extent along its ray: no label crosses the rim.
    ax.set_xticks([])
    outer = [(a, dict(text=d, fontsize=8, color=TASK_TXT[t]))
             for a, (_, d, t) in zip(angles, TESTSETS)]
    outer = [(a, ax.annotate(xy=(a, R_MAX), xytext=(0, 0), textcoords='offset points', ha='center',
                             va='center', annotation_clip=False, **kw)) for a, kw in outer]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for a, txt in outer:
        bb = txt.get_window_extent(rend)
        w, h = bb.width / fig.dpi * 72, bb.height / fig.dpi * 72
        u = np.array([np.sin(a), np.cos(a)])
        txt.xyann = tuple((OUTER_LABEL_GAP + w / 2 * abs(u[0]) + h / 2 * abs(u[1])) * u)

    # ── Legend: Ours-first, all three entries on one row below the radar ────
    # Spacing keeps the 8 pt row inside the spoke-label extent of the 2.8 in canvas.
    handles = [Line2D([], [], lw=LINE[k]['lw'], ls=LINE[k]['ls'], label=LINE[k]['label'], **marker_kw(LINE[k]))
               for k in ['BiRefNet-V2', 'BiRefNet', 'Specialist']]
    leg = fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=8, handlelength=1.4,
                     handletextpad=0.3, columnspacing=0.6, labelspacing=0.28,
                     borderpad=0.0, borderaxespad=0.0)

    margins = solve_layout(fig, ax, leg)

    # Rings are drawn after the layout solve: each gap is sized from its label's printed extent.
    r = fig.canvas.get_renderer()
    radius_pt = ax.get_window_extent(r).width / 2 / fig.dpi * 72
    for ring in RINGS:
        t_r = t_ring[ring]
        bb = ring_txt[ring].get_window_extent(r)
        w, h = bb.width / fig.dpi * 72, bb.height / fig.dpi * 72
        rho = (ring - R_MIN) / (R_MAX - R_MIN) * radius_pt
        half = (w / 2) * abs(np.cos(t_r)) + (h / 2) * abs(np.sin(t_r)) + RING_LABEL_CLEAR
        gap = np.arcsin(min(1.0, half / rho))
        th = np.linspace(t_r + gap, t_r + 2 * np.pi - gap, 400)
        ax.plot(th, np.full_like(th, ring), color='#B8B8B8', lw=0.4, alpha=0.7, zorder=1)

    # Title box centre on the ray, its farthest corner OUTER_LABEL_GAP inside the rim.
    bb = title.get_window_extent(r)
    w, h = bb.width / fig.dpi * 72, bb.height / fig.dpi * 72
    a, c = abs(np.sin(t_lbl)), abs(np.cos(t_lbl))
    k, q = a * w + c * h, radius_pt - OUTER_LABEL_GAP
    d = (-k + np.sqrt(k * k - w * w - h * h + 4 * q * q)) / 2
    title.set_position((t_lbl, R_MIN + d / radius_pt * (R_MAX - R_MIN)))

    # Pin output to the solved canvas: do NOT use bbox_inches='tight'
    for ext in ('pdf', 'png'):
        out = out_dir / f'sota_radar.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')
    print(f'Canvas {FIG_W:.3f} x {fig.get_figheight():.4f} in; ink margins L/R/T/B (pt) = '
          + ' / '.join(f'{m:.2f}' for m in margins))

    plt.close(fig)


if __name__ == '__main__':
    main()
