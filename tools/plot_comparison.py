"""Generate 4 comparison plots from tools/data/benchmark_data.json.

Plots (each saved as PNG, >=300 DPI, to tools/vis_res/):
  1. comp_1_perf_params  — maxFm vs trainable params (log x)
  2. comp_2_perf_fps     — maxFm vs FPS @ 1024²
  3. comp_3_max_res      — bar chart: max trainable resolution
  4. comp_4_fps_macs     — scatter: FPS vs GMACs @ 1024²  (↖ better)

Usage:
    conda activate cv
    python tools/plot_comparison.py                # all 4 plots
    python tools/plot_comparison.py --plot 1       # single plot
    python tools/plot_comparison.py --dataset DIS-VD --bs 1 --resolution 1024
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import _bench_utils as bu


VIS_DIR = Path(__file__).resolve().parent / 'vis_res'
DEFAULT_COLOR = '#4D96FF'
DEFAULT_MARKER = 'o'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 1.2,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'legend.fontsize': 10,
    'legend.frameon': False,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,  # delivery convention: PNG only, >=300 DPI
})


def _style(m: dict) -> dict:
    return {
        'color': m.get('_color', DEFAULT_COLOR),
        'marker': m.get('_marker', DEFAULT_MARKER),
        'highlight': bool(m.get('_highlight')),
    }


def _annotate(ax, x, y, label, style, dx=8, dy=8):
    ax.annotate(
        label, xy=(x, y), xytext=(dx, dy), textcoords='offset points',
        fontsize=10, fontweight='bold' if style['highlight'] else 'normal',
        color=style['color'],
    )


def _save(fig, stem: str, formats=('png',)):
    # PNG-only by default per the figure delivery convention (PDF/SVG on request).
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(VIS_DIR / f"{stem}.{ext}")
    print(f"  saved → {VIS_DIR}/{stem}.{{{','.join(formats)}}}")


def _scatter_plot(methods, x_getter, y_getter, x_label, y_label, title, stem, log_x=False):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    plotted = 0
    for name, m in methods.items():
        x = x_getter(m)
        y = y_getter(m)
        if x is None or y is None:
            continue
        s = _style(m)
        size = 360 if s['highlight'] else 180
        lw = 1.8 if s['highlight'] else 1.2
        ax.scatter(
            x, y, s=size, marker=s['marker'],
            facecolor=s['color'], edgecolor='#222222', linewidths=lw,
            zorder=3 if s['highlight'] else 2, alpha=0.95,
        )
        _annotate(ax, x, y, name, s)
        plotted += 1

    if log_x:
        ax.set_xscale('log')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    if plotted == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes, color='#888')
    _save(fig, stem)
    plt.close(fig)


def plot_1_perf_params(methods, dataset: str):
    def y(m):
        return ((m.get('performance') or {}).get(dataset) or {}).get('maxFm')

    def x(m):
        return (m.get('params') or {}).get('trainable_M')

    _scatter_plot(
        methods, x, y,
        x_label='Trainable Parameters (M, log scale)',
        y_label=f'maxFm on {dataset}',
        title='Performance vs Trainable Parameters',
        stem='comp_1_perf_params',
        log_x=True,
    )


def plot_2_perf_fps(methods, dataset: str):
    def y(m):
        return ((m.get('performance') or {}).get(dataset) or {}).get('maxFm')

    def x(m):
        fps = m.get('fps') or {}
        return fps.get('1024')

    _scatter_plot(
        methods, x, y,
        x_label='FPS @ 1024² (BF16, single image)',
        y_label=f'maxFm on {dataset}',
        title='Performance vs Inference Speed',
        stem='comp_2_perf_fps',
    )


def plot_3_max_res(methods, bs: int):
    fig, ax = plt.subplots(figsize=(8, 5.5))

    rows = []
    for name, m in methods.items():
        mtr = m.get('max_trainable_resolution') or {}
        if not mtr:
            continue
        # Prefer any key with bs=<bs>. Among matches pick largest value.
        vals = [v for k, v in mtr.items() if k.endswith(f"_bs{bs}") and v is not None]
        if not vals:
            continue
        rows.append((name, max(vals), _style(m)))

    if not rows:
        ax.text(0.5, 0.5, f'No max-resolution data for bs={bs}',
                ha='center', va='center', transform=ax.transAxes, color='#888')
    else:
        rows.sort(key=lambda r: r[1])
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        colors = [r[2]['color'] for r in rows]
        edges = ['#111111' if r[2]['highlight'] else '#555555' for r in rows]
        lws = [2.2 if r[2]['highlight'] else 1.0 for r in rows]

        bars = ax.bar(names, vals, color=colors, edgecolor=edges, linewidth=lws, alpha=0.9)
        for bar, v, r in zip(bars, vals, rows):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.015,
                f'{v}', ha='center', fontsize=11,
                fontweight='bold' if r[2]['highlight'] else 'normal',
            )

    ax.set_ylabel(f'Max Trainable Resolution (bs={bs})')
    ax.set_title('Max Trainable Resolution by Method')
    if rows:
        ax.set_ylim(0, max(vals) * 1.15)
    _save(fig, 'comp_3_max_res')
    plt.close(fig)


def plot_4_fps_macs(methods, resolution: int):
    """Scatter: X=GMACs, Y=FPS, both at the same resolution. Upper-left is better."""
    res_key = str(resolution)
    macs_key = f'gmacs_{resolution}'

    def x(m):
        return (m.get('params') or {}).get(macs_key)

    def y(m):
        return (m.get('fps') or {}).get(res_key)

    _scatter_plot(
        methods, x, y,
        x_label=f'Computational Cost (GMACs @ {resolution}²)',
        y_label=f'FPS @ {resolution}² (BF16, batch=1)',
        title=f'Inference Efficiency @ {resolution}²  (↖ better)',
        stem='comp_4_fps_macs',
    )


PLOT_FNS = {
    1: plot_1_perf_params,
    2: plot_2_perf_fps,
    3: plot_3_max_res,
    4: plot_4_fps_macs,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', type=int, choices=[1, 2, 3, 4], default=None,
                        help='Plot index (1–4). Default: generate all.')
    parser.add_argument('--dataset', default='DIS-VD', help='Dataset for maxFm lookup (plots 1, 2)')
    parser.add_argument('--bs', type=int, default=1, help='Batch size for max-res plot (plot 3)')
    parser.add_argument('--resolution', type=int, default=1024,
                        help='Resolution for FPS/GMACs lookup (plot 4).')
    args = parser.parse_args()

    data = bu.load_json()
    methods = data.get('methods', {})
    print(f"Methods in JSON: {list(methods)}")

    indices = [args.plot] if args.plot else [1, 2, 3, 4]
    for i in indices:
        print(f"[plot {i}]")
        fn = PLOT_FNS[i]
        if i == 3:
            fn(methods, args.bs)
        elif i == 4:
            fn(methods, args.resolution)
        else:
            fn(methods, args.dataset)


if __name__ == '__main__':
    main()
