#!/usr/bin/env python3
"""FPS vs maxFm — resolution / IR trade-off plot for the BiRefNet2 TPAMI paper.

Three deployment regimes, two panels (DIS-VD + DIS-TE avg over 1-4):
  A — Decoupled       (backbone size ∈ {1024,768,512,384}, IR fixed at 1024)
  B — Synced w/o IR   (size = IR ∈ {1024,768,512,384}, IR disabled)
  C — Synced w/ IR    (size = IR ∈ {1024,768,512,384})

Layout: panels stacked vertically; single log-scale x-axis spans the full
FPS range so each strategy's 4-point line is rendered as a continuous curve
with consistent slope (no broken axis). Designed for single-column figure
environment (~3.5" wide); the saved PDF is pinned to the figsize so LaTeX
renders 1:1 with no font shrinkage.

Output: tools/vis_res/fps_vs_maxfm.{pdf,png}
"""
from pathlib import Path

import matplotlib.pyplot as plt


# ── Mandatory publication rcParams (Arial + editable PDF text) ───────────────
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['mathtext.fontset'] = 'stixsans'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['legend.frameon'] = False


# ── Data ─────────────────────────────────────────────────────────────────────
TE_SUBSETS = ['DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4']
DERIVED = 'DIS-TEs'

# FPS: bf16 autocast, bs1, no torch.compile, RTX A4500 (re-measured 2026-06-11
# to match the codebase default precision; previous values were pure-fp32
# forward on the same GPU — ~5x lower at 1024). maxFm values unchanged.
A_DATA = [
    # (label, backbone_size, ir_size, fps, {testset: maxFm})
    ('A0', 1024, 1024, 4.53, {'DIS-VD': .9225, 'DIS-TE1': .8950, 'DIS-TE2': .9345, 'DIS-TE3': .9375, 'DIS-TE4': .9320}),
    ('A1',  768, 1024, 5.81, {'DIS-VD': .9155, 'DIS-TE1': .9000, 'DIS-TE2': .9310, 'DIS-TE3': .9370, 'DIS-TE4': .9305}),
    ('A2',  512, 1024, 7.08, {'DIS-VD': .9123, 'DIS-TE1': .8920, 'DIS-TE2': .9253, 'DIS-TE3': .9310, 'DIS-TE4': .9247}),
    ('A3',  384, 1024, 7.43, {'DIS-VD': .9100, 'DIS-TE1': .8900, 'DIS-TE2': .9253, 'DIS-TE3': .9287, 'DIS-TE4': .9207}),
]
B_DATA = [
    ('B0', 1024,    0,  6.02, {'DIS-VD': .9110, 'DIS-TE1': .8930, 'DIS-TE2': .9297, 'DIS-TE3': .9287, 'DIS-TE4': .9083}),
    ('B1',  768,    0, 12.23, {'DIS-VD': .8950, 'DIS-TE1': .8840, 'DIS-TE2': .9190, 'DIS-TE3': .9200, 'DIS-TE4': .8933}),
    ('B2',  512,    0, 26.06, {'DIS-VD': .8730, 'DIS-TE1': .8687, 'DIS-TE2': .9007, 'DIS-TE3': .9000, 'DIS-TE4': .8640}),
    ('B3',  384,    0, 30.75, {'DIS-VD': .8537, 'DIS-TE1': .8470, 'DIS-TE2': .8797, 'DIS-TE3': .8783, 'DIS-TE4': .8357}),
]
C_DATA = [
    ('C0', 1024, 1024,  4.53, {'DIS-VD': .9225, 'DIS-TE1': .8950, 'DIS-TE2': .9345, 'DIS-TE3': .9375, 'DIS-TE4': .9320}),
    ('C1',  768,  768,  8.91, {'DIS-VD': .9177, 'DIS-TE1': .8963, 'DIS-TE2': .9267, 'DIS-TE3': .9360, 'DIS-TE4': .9250}),
    ('C2',  512,  512, 19.33, {'DIS-VD': .9030, 'DIS-TE1': .8840, 'DIS-TE2': .9170, 'DIS-TE3': .9243, 'DIS-TE4': .9080}),
    ('C3',  384,  384, 22.85, {'DIS-VD': .8903, 'DIS-TE1': .8693, 'DIS-TE2': .9073, 'DIS-TE3': .9117, 'DIS-TE4': .8927}),
]


# ── Visual tokens (red hero / neutral grey / accent teal) ────────────────────
STYLES = {
    'A': dict(color='#B64342', marker='D', ls='-',  ms=5.0, lw=1.6,
              label='A: Decoupled'),
    'B': dict(color='#9C9C9C', marker='s', ls='--', ms=4.5, lw=1.4,
              label='B: Synced w/o IR'),
    'C': dict(color='#42949E', marker='o', ls='-.', ms=5.0, lw=1.5,
              label='C: Synced w/ IR'),
}

PANELS = [
    ('DIS-VD',  'DIS-VD'),
    (DERIVED,   'DIS-TEs (TE1–TE4)'),
]

XLIM = (4.0, 34.0)
XTICKS = [5, 10, 20, 30]


def _maxfm(fm_dict, ts):
    if ts == DERIVED:
        return sum(fm_dict[t] for t in TE_SUBSETS) / len(TE_SUBSETS)
    return fm_dict[ts]


def _plot_series(ax, pts, style):
    if not pts:
        return
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=style['color'], marker=style['marker'], ls=style['ls'],
            ms=style['ms'], lw=style['lw'],
            markeredgecolor='white', markeredgewidth=0.5)


def main():
    out_dir = Path(__file__).parent / 'vis_res'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Source figsize matches single-column \linewidth (~3.5"); we pin the
    # saved PDF to this size (no bbox_inches='tight') so LaTeX renders 1:1.
    fig = plt.figure(figsize=(3.5, 3.4))
    gs = fig.add_gridspec(2, 1, hspace=0.45)

    panel_axes = []
    for i, (ts, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[i, 0])
        panel_axes.append((ax, title))

        for data, key in [(A_DATA, 'A'), (B_DATA, 'B'), (C_DATA, 'C')]:
            s = STYLES[key]
            avail = sorted(
                ((fps, _maxfm(fm, ts)) for _, _, _, fps, fm in data),
                key=lambda p: p[0],
            )
            _plot_series(ax, avail, s)

        ax.set_xscale('log')
        ax.set_xlim(*XLIM)
        ax.set_xticks(XTICKS)
        ax.set_xticklabels([str(t) for t in XTICKS])  # plain integer labels
        ax.minorticks_off()
        ax.set_ylim(0.84, 0.94)
        ax.set_ylabel('maxFm', fontsize=9, color='#222', labelpad=2)
        ax.tick_params(labelsize=8, labelcolor='#444', length=2.5, pad=2)
        ax.grid(True, axis='y', alpha=0.3, lw=0.5)

    # Tighten internal margins; left must leave room for the rotated y-label
    # plus tick labels (3-decimal floats). Pinned bbox clips anything outside.
    fig.subplots_adjust(top=0.81, bottom=0.11, left=0.18, right=0.985)

    # Panel titles, centred above each axes
    for ax, title in panel_axes:
        pos = ax.get_position()
        cx = (pos.x0 + pos.x1) / 2
        cy = pos.y1 + 0.012
        fig.text(cx, cy, title,
                 ha='center', va='bottom',
                 fontsize=9.5, fontweight='bold', color='#1A1A1A')

    # Shared x-axis label (hugs figure bottom)
    fig.text(0.5, 0.005, 'Inference FPS  (single GPU, batch=1, log scale)',
             ha='center', va='bottom', fontsize=8.5, color='#222')

    # Common legend at top (3 columns, short labels fit in 3.5")
    legend_handles = []
    for key in ('A', 'B', 'C'):
        s = STYLES[key]
        line, = plt.plot([], [], color=s['color'], marker=s['marker'], ls=s['ls'],
                         ms=s['ms'], lw=s['lw'], label=s['label'])
        legend_handles.append(line)
    fig.legend(handles=legend_handles,
               loc='upper center', bbox_to_anchor=(0.5, 0.975),
               ncol=3, fontsize=7.5, columnspacing=1.0, handlelength=2.0,
               handletextpad=0.4)

    # Pin output to figsize: do NOT use bbox_inches='tight'
    for ext in ('pdf', 'png'):
        out = out_dir / f'fps_vs_maxfm.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')

    plt.close(fig)


if __name__ == '__main__':
    main()
