"""Plot FPS vs maxFm across resolution / IR strategies, per testset.

Three strategies (different color + marker + linestyle):
  A — Decoupled         (size ∈ {1024,768,512,384}, IR=1024, IR ON)
  B — Synced no-IR      (size=IR ∈ {1024,768,512,384}, IR=0, IR OFF)
  C — Synced with IR    (size=IR ∈ {1024,768,512,384}, IR ON)

X-axis is broken-axis linear — left segment covers low-FPS region (A series + B0/B1),
right segment covers high-FPS region (B2/B3). C series will populate when training lands.

Output: tools/vis_res/fps_vs_maxfm/<testset>.{png,pdf}
"""
from pathlib import Path
import matplotlib.pyplot as plt

TESTSETS_RAW = ['DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4']
TE_SUBSETS = ['DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4']
DERIVED = 'DIS-TEs'  # mean over the 4 TE subsets
TESTSETS_ALL = ['DIS-VD', DERIVED] + TE_SUBSETS  # all individual + DIS-TEs derived
TESTSETS = TESTSETS_RAW  # for raw data dict construction below


def _maxfm(fm_dict, ts):
    """Look up maxFm; for DIS-TEs returns the mean over TE_SUBSETS, else direct."""
    if ts == DERIVED:
        vals = [fm_dict[t] for t in TE_SUBSETS]
        if any(v is None for v in vals):
            return None
        return sum(vals) / len(vals)
    return fm_dict.get(ts)

# Per-strategy visual config
STYLES = {
    'A': dict(color='#1f77b4', marker='o', linestyle='-',  markersize=9, linewidth=2.2,
              short_label='A — Decoupled (IR=1024)'),
    'B': dict(color='#d62728', marker='s', linestyle='--', markersize=9, linewidth=2.0,
              short_label='B — Synced no-IR (IR=0)'),
    'C': dict(color='#2ca02c', marker='^', linestyle='-.', markersize=10, linewidth=2.0,
              short_label='C — Synced with IR'),
}

A_DATA = [
    ('A0', 1024, 1024, 0.92, {'DIS-VD': .9225, 'DIS-TE1': .8950, 'DIS-TE2': .9345, 'DIS-TE3': .9375, 'DIS-TE4': .9320}),
    ('A1',  768, 1024, 1.21, {'DIS-VD': .9155, 'DIS-TE1': .9000, 'DIS-TE2': .9310, 'DIS-TE3': .9370, 'DIS-TE4': .9305}),
    ('A2',  512, 1024, 1.44, {'DIS-VD': .9123, 'DIS-TE1': .8920, 'DIS-TE2': .9253, 'DIS-TE3': .9310, 'DIS-TE4': .9247}),
    ('A3',  384, 1024, 1.53, {'DIS-VD': .9100, 'DIS-TE1': .8900, 'DIS-TE2': .9253, 'DIS-TE3': .9287, 'DIS-TE4': .9207}),
]
B_DATA = [
    ('B0', 1024,    0,  0.94, {'DIS-VD': .9110, 'DIS-TE1': .8930, 'DIS-TE2': .9297, 'DIS-TE3': .9287, 'DIS-TE4': .9083}),
    ('B1',  768,    0,  2.54, {'DIS-VD': .8950, 'DIS-TE1': .8840, 'DIS-TE2': .9190, 'DIS-TE3': .9200, 'DIS-TE4': .8933}),
    ('B2',  512,    0,  7.95, {'DIS-VD': .8730, 'DIS-TE1': .8687, 'DIS-TE2': .9007, 'DIS-TE3': .9000, 'DIS-TE4': .8640}),
    ('B3',  384,    0, 15.97, {'DIS-VD': .8537, 'DIS-TE1': .8470, 'DIS-TE2': .8797, 'DIS-TE3': .8783, 'DIS-TE4': .8357}),
]
C_DATA = [
    ('C0', 1024, 1024,  0.92, {'DIS-VD': .9225, 'DIS-TE1': .8950, 'DIS-TE2': .9345, 'DIS-TE3': .9375, 'DIS-TE4': .9320}),
    ('C1',  768,  768,  2.34, {'DIS-VD': .9177, 'DIS-TE1': .8963, 'DIS-TE2': .9267, 'DIS-TE3': .9360, 'DIS-TE4': .9250}),
    ('C2',  512,  512,  7.07, {'DIS-VD': .9030, 'DIS-TE1': .8840, 'DIS-TE2': .9170, 'DIS-TE3': .9243, 'DIS-TE4': .9080}),
    ('C3',  384,  384, 14.07, {'DIS-VD': .8903, 'DIS-TE1': .8693, 'DIS-TE2': .9073, 'DIS-TE3': .9117, 'DIS-TE4': .8927}),
]

OUT_DIR = Path(__file__).resolve().parent / 'vis_res' / 'fps_vs_maxfm'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Broken-axis ranges
LEFT_XLIM = (0.7, 3.0)     # A series + B0 + B1 + C0 + C1
RIGHT_XLIM = (6.5, 17.0)   # B2, B3, C2, C3


def _split_pts(pts):
    """Split points into (left_segment, right_segment) sorted by FPS."""
    pts = sorted(pts, key=lambda p: p[3])
    left = [p for p in pts if LEFT_XLIM[0] <= p[3] <= LEFT_XLIM[1]]
    right = [p for p in pts if RIGHT_XLIM[0] <= p[3] <= RIGHT_XLIM[1]]
    return left, right


def _plot_segment(ax, pts, ts, style, annotate):
    """Plot one strategy's data on one axis (left or right)."""
    avail = [(c, inp, ir, fps, _maxfm(fm, ts)) for c, inp, ir, fps, fm in pts if _maxfm(fm, ts) is not None]
    if not avail:
        return
    fps_arr = [p[3] for p in avail]
    fm_arr = [p[4] for p in avail]
    ax.plot(fps_arr, fm_arr,
            color=style['color'], marker=style['marker'], linestyle=style['linestyle'],
            markersize=style['markersize'], linewidth=style['linewidth'])
    if annotate:
        for cell, inp, ir, fps, fm_val in avail:
            ax.annotate(f'{cell}\n(in={inp},IR={ir})',
                        xy=(fps, fm_val), xytext=(7, -2), textcoords='offset points',
                        fontsize=7.5, color=style['color'])


def _draw_break_marks(ax_left, ax_right):
    """Draw the diagonal break ticks on the inner spines."""
    d = 0.012
    # Hide inner spines
    ax_left.spines['right'].set_visible(False)
    ax_right.spines['left'].set_visible(False)
    ax_left.tick_params(labelright=False, right=False)
    ax_right.tick_params(labelleft=False, left=False)
    kwargs = dict(transform=ax_left.transAxes, color='k', clip_on=False, linewidth=1)
    ax_left.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    ax_left.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)
    kwargs.update(transform=ax_right.transAxes)
    ax_right.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax_right.plot((-d, +d), (-d, +d), **kwargs)


def plot_testset(ts):
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, sharey=True, figsize=(10, 6),
        gridspec_kw={'width_ratios': [3, 2.5], 'wspace': 0.05}
    )

    # Plot all strategies on both axes; xlim does the clipping
    for data, key in [(A_DATA, 'A'), (B_DATA, 'B'), (C_DATA, 'C')]:
        style = STYLES[key]
        left, right = _split_pts(data)
        _plot_segment(ax_l, left, ts, style, annotate=True)
        _plot_segment(ax_r, right, ts, style, annotate=True)

    # Legend proxy lines: keep labels short — per-point (input, IR) is already annotated.
    legend_handles = []
    for key in ('A', 'B', 'C'):
        s = STYLES[key]
        line, = ax_l.plot([], [], color=s['color'], marker=s['marker'],
                          linestyle=s['linestyle'], markersize=s['markersize'],
                          linewidth=s['linewidth'], label=s['short_label'])
        legend_handles.append(line)

    ax_l.set_xlim(*LEFT_XLIM)
    ax_r.set_xlim(*RIGHT_XLIM)
    _draw_break_marks(ax_l, ax_r)

    # Ticks: integer-friendly on left, even spacing on right
    ax_l.set_xticks([0.92, 1.21, 1.44, 1.53, 2.34, 2.54])
    ax_l.set_xticklabels(['0.92', '1.21', '1.44', '1.53', '2.34', '2.54'], rotation=30, fontsize=8)
    ax_r.set_xticks([7.07, 7.95, 14.07, 15.97])
    ax_r.set_xticklabels(['7.07', '7.95', '14.07', '15.97'], rotation=30, fontsize=8)

    ax_l.set_ylabel('maxFm (best-epoch, run-averaged)')
    ax_l.grid(True, alpha=0.3)
    ax_r.grid(True, alpha=0.3)
    fig.text(0.5, 0.015, 'Inference FPS (1×A4500, batch=1, no compile, no AMP) — break in axis between A/B-low and B-high',
             ha='center', fontsize=9)
    fig.suptitle(f'FPS vs maxFm — {ts}', y=0.98, fontsize=12)
    ax_l.legend(handles=legend_handles, loc='lower left', fontsize=8.5)

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_png = OUT_DIR / f'fps_vs_maxfm_{ts}.png'
    fig.savefig(out_png, dpi=150)
    fig.savefig(OUT_DIR / f'fps_vs_maxfm_{ts}.pdf')
    plt.close(fig)
    print(f"  → {out_png}")


def plot_combined():
    """2-panel combined figure (DIS-VD + DIS-TEs derived) with broken axis."""
    from matplotlib.gridspec import GridSpec
    panels = ['DIS-VD', DERIVED]
    fig = plt.figure(figsize=(14, 5.5))
    gs = GridSpec(1, 4, width_ratios=[3, 2.5] * len(panels), wspace=0.05, figure=fig)

    for i, ts in enumerate(panels):
        ax_l = fig.add_subplot(gs[0, 2 * i])
        ax_r = fig.add_subplot(gs[0, 2 * i + 1], sharey=ax_l)

        for data, key in [(A_DATA, 'A'), (B_DATA, 'B'), (C_DATA, 'C')]:
            style = STYLES[key]
            left, right = _split_pts(data)
            _plot_segment(ax_l, left, ts, style, annotate=False)
            _plot_segment(ax_r, right, ts, style, annotate=False)
            for c, inp, ir, fps, fm_dict in data:
                fm_val = _maxfm(fm_dict, ts)
                if fm_val is None:
                    continue
                ax = ax_l if fps <= LEFT_XLIM[1] else ax_r
                ax.annotate(f'{inp}', xy=(fps, fm_val), xytext=(4, -1),
                            textcoords='offset points', fontsize=7, color=style['color'])

        ax_l.set_xlim(*LEFT_XLIM)
        ax_r.set_xlim(*RIGHT_XLIM)
        _draw_break_marks(ax_l, ax_r)
        ax_l.set_xticks([0.92, 1.21, 1.44, 1.53, 2.34, 2.54])
        ax_l.set_xticklabels(['0.92', '1.21', '1.44', '1.53', '2.34', '2.54'], rotation=30, fontsize=7)
        ax_r.set_xticks([7.07, 7.95, 14.07, 15.97])
        ax_r.set_xticklabels(['7.07', '7.95', '14.07', '15.97'], rotation=30, fontsize=7)
        ax_l.grid(True, alpha=0.3)
        ax_r.grid(True, alpha=0.3)
        ax_l.set_title(ts, fontsize=11, x=1.0)
        if i == 0:
            ax_l.set_ylabel('maxFm')
            legend_handles = []
            for key in ('A', 'B', 'C'):
                s = STYLES[key]
                line, = ax_l.plot([], [], color=s['color'], marker=s['marker'],
                                  linestyle=s['linestyle'], markersize=s['markersize'],
                                  linewidth=s['linewidth'], label=s['short_label'])
                legend_handles.append(line)
            ax_l.legend(handles=legend_handles, fontsize=8, loc='lower left')

    fig.text(0.5, 0.02, 'Inference FPS (1×A4500, batch=1; broken axis)',
             ha='center', fontsize=9)
    fig.suptitle('FPS vs maxFm — A (Decoupled) / B (Synced no-IR) / C (Synced w/ IR)',
                 y=1.00, fontsize=11)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    out = OUT_DIR / 'fps_vs_maxfm_combined.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fps_vs_maxfm_combined.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"  → {out}")


def plot_all():
    """6-panel grid: DIS-VD, DIS-TEs, DIS-TE1-4 (2 rows × 3 cols)."""
    from matplotlib.gridspec import GridSpec
    panels = ['DIS-VD', DERIVED, 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4']
    fig = plt.figure(figsize=(21, 9))
    gs = GridSpec(2, 6, width_ratios=[3, 2.5] * 3, hspace=0.30, wspace=0.05, figure=fig)

    for idx, ts in enumerate(panels):
        r, c = divmod(idx, 3)
        ax_l = fig.add_subplot(gs[r, 2 * c])
        ax_r = fig.add_subplot(gs[r, 2 * c + 1], sharey=ax_l)

        for data, key in [(A_DATA, 'A'), (B_DATA, 'B'), (C_DATA, 'C')]:
            style = STYLES[key]
            left, right = _split_pts(data)
            _plot_segment(ax_l, left, ts, style, annotate=False)
            _plot_segment(ax_r, right, ts, style, annotate=False)
            for cell, inp, ir, fps, fm_dict in data:
                fm_val = _maxfm(fm_dict, ts)
                if fm_val is None:
                    continue
                ax = ax_l if fps <= LEFT_XLIM[1] else ax_r
                ax.annotate(f'{inp}', xy=(fps, fm_val), xytext=(4, -1),
                            textcoords='offset points', fontsize=7, color=style['color'])

        ax_l.set_xlim(*LEFT_XLIM)
        ax_r.set_xlim(*RIGHT_XLIM)
        _draw_break_marks(ax_l, ax_r)
        ax_l.set_xticks([0.92, 1.21, 1.44, 1.53, 2.34, 2.54])
        ax_l.set_xticklabels(['0.92', '1.21', '1.44', '1.53', '2.34', '2.54'], rotation=30, fontsize=6.5)
        ax_r.set_xticks([7.07, 7.95, 14.07, 15.97])
        ax_r.set_xticklabels(['7.07', '7.95', '14.07', '15.97'], rotation=30, fontsize=6.5)
        ax_l.grid(True, alpha=0.3)
        ax_r.grid(True, alpha=0.3)
        ax_l.set_title(ts, fontsize=11, x=1.0)
        if c == 0:
            ax_l.set_ylabel('maxFm')
        if idx == 0:
            legend_handles = []
            for key in ('A', 'B', 'C'):
                s = STYLES[key]
                line, = ax_l.plot([], [], color=s['color'], marker=s['marker'],
                                  linestyle=s['linestyle'], markersize=s['markersize'],
                                  linewidth=s['linewidth'], label=s['short_label'])
                legend_handles.append(line)
            ax_l.legend(handles=legend_handles, fontsize=8, loc='lower left')

    fig.text(0.5, 0.01, 'Inference FPS (1×A4500, batch=1; broken axis)',
             ha='center', fontsize=10)
    fig.suptitle('FPS vs maxFm — A (Decoupled) / B (Synced no-IR) / C (Synced w/ IR)',
                 y=0.995, fontsize=12)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    out = OUT_DIR / 'fps_vs_maxfm_all.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fps_vs_maxfm_all.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"  → {out}")


if __name__ == '__main__':
    print(f"Output dir: {OUT_DIR}")
    for ts in TESTSETS_ALL:
        plot_testset(ts)
    plot_combined()
    plot_all()
    print("Done.")
