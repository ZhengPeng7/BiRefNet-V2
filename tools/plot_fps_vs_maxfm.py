#!/usr/bin/env python3
"""FPS vs maxFm — resolution / IR trade-off plot for the BiRefNet2 TPAMI paper (Fig.8).

Four RE-TRAINED deployment regimes from the figres cells of two waves
(rebuild_all_from_zero + figres_wave2_n2, N=4 per swept point since 2026-08-09):
every (backbone_size x ir_size)
combination is trained FROM SCRATCH on the final locked architecture, so the
decoupled/no-IR points are real trained models — not inference-only re-runs of one
1024 ckpt (which collapsed off-resolution).

  C  Synced        size = IR = R   figres_synced_{384,512,768}
  A  Decoupled     size = R, IR @ 1024   figres_input_down_ir1024_*
  D  Reverse-dec.  size @ 1024, IR = R   figres_ir_down_input1024_*
  B  Synced no-IR  size = IR = R, dec_ipt=False   figres_synced_no_ir_* (OR still on)

R in {768, 512, 384}; the 1024 anchor (A/C/D converge = full model) is the
the Table 5 Full pool (N=4, .9328+-.0015: same configuration, one number paper-wide);
B_1024 = loo_wo_inward_reference (N=4, .9175) = the Table 5 '+ OR + DB' row. Accuracy =
DIS-VD maxFm, per-run-top1 mean, the same protocol as every table (recompute via
tools/dis_stats_core.py --agg top1).
FPS = local RTX 5090, bf16 autocast, bs1, no torch.compile, warmup5 + 30 timed
(2026-07; architecture unchanged since, so the axis remains valid).

Layout: single-column panel (3.5"), log-scale per-image-runtime axis (ms = 1000/FPS).
The inset magnifies its zoom box on both axes (main() prints the per-axis factors).
Saved PDF pinned to figsize so LaTeX renders 1:1.
Usage: python plot_fps_vs_maxfm.py [--out-dir DIR]   (default: tools/vis_res/)
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt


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
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['legend.frameon'] = False


# Per-run top1, N=4, ddof=1: figres_wave2_n2/RESULTS.md; 1024 anchors reuse Table 5.
# The matched-runtime gain interpolates curve A in log FPS at D's 384 point.
SYSTEMS = {
    'C': dict(color='#B64342', ls='-',  lw=1.7,
              label='Input and IR both at $R$',
# node: figres_synced_384; figres_synced_512; figres_synced_768; full_model_default carrier:plot_fps_vs_maxfm_63
              pts=[(18.02, .9328, 1024, .0015), (32.56, .9243, 768, .0025), (63.36, .9133, 512, .0013), (88.53, .9020, 384, .0020)]),
    'A': dict(color='#2E8B94', ls='--', lw=1.4,
              label='Input at $R$, IR at 1024',
# node: figres_input_down_ir1024_384; figres_input_down_ir1024_512; figres_input_down_ir1024_768; full_model_default carrier:plot_fps_vs_maxfm_66
              pts=[(18.02, .9328, 1024, .0015), (24.63, .9243, 768, .0038), (30.95, .9195, 512, .0033), (33.48, .9158, 384, .0010)]),
    'D': dict(color='#D98A2B', ls='-.', lw=1.4,
              label='Input at 1024, IR at $R$',
# node: figres_ir_down_input1024_384; figres_ir_down_input1024_512; figres_ir_down_input1024_768; full_model_default carrier:plot_fps_vs_maxfm_69
              pts=[(18.02, .9328, 1024, .0015), (21.51, .9278, 768, .0013), (25.30, .9240, 512, .0032), (26.41, .9165, 384, .0034)]),
    'B': dict(color='#8A8F96', ls=':',  lw=1.3,
              label='Input at $R$, no IR',
# node: figres_synced_no_ir_384; figres_synced_no_ir_512; figres_synced_no_ir_768; loo_wo_inward_reference carrier:plot_fps_vs_maxfm_72
              pts=[(25.72, .9175, 1024, .0042), (46.37, .9080, 768, .0029), (84.93, .8858, 512, .0017), (112.47, .8638, 384, .0026)]),
}

R2MARKER = {1024: 'o', 768: 'D', 512: 's', 384: '^'}
MARKER_MS = {'o': 5.0, 'D': 4.3, 's': 4.5, '^': 4.8}   # visually equalized sizes

# x-axis = per-image runtime in ms (= 1000 / FPS); the pts store measured FPS.
XLIM = (8.0, 63.0)
XTICKS = [10, 20, 30, 40, 50]
YLIM = (0.855, 0.940)
YTICKS = [0.86, 0.88, 0.90, 0.92, 0.94]

# Inset over the congested near-anchor region (zoom box = INSET_XLIM x INSET_YLIM).
INSET_XLIM = (28.0, 59.5)
INSET_YLIM = (0.9090, 0.9362)           # bottom margin keeps the in-frame runtime labels off the data
INSET_YTICKS = [0.92, 0.93]
# main-axes fraction; top <= 0.55 clears the grey 768 point, right edge flush so no grid stubs show beside it
INSET_RECT = (0.45, 0.03, 0.55, 0.52)
RES_ROW_TOP = 0.906                      # top of the R-marker legend row (figure fraction)
FRAME_COLOR = '#4A4A4A'                  # inset frame
ZOOM_COLOR = '#666666'                   # zoom box + connectors: lighter than the frame, unlike the grey no-IR series


def tick_text(v):
    return f'{v:.2f}'.lstrip('0')   # '.94' notation, as in the other quantitative figures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'vis_res')
    out_dir = ap.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.5, 3.174))
    # left pinned so the 9pt y-label clears the canvas edge
    fig.subplots_adjust(top=0.826, bottom=0.100, left=0.118, right=0.985)

    def draw_curves(target):
        for key in ('D', 'A', 'B', 'C'):  # C (hero) drawn last = on top
            s = SYSTEMS[key]
            z = 3 if key == 'C' else 2
            # convert measured FPS -> per-image runtime (ms) for the x-axis
            pts = sorted(((1000.0 / fps, y, r, sd) for fps, y, r, sd in s['pts']), key=lambda p: p[0])
            xs, ys, _, sds = zip(*pts)
            target.plot(xs, ys, color=s['color'], ls=s['ls'], lw=s['lw'], zorder=z)
            # y error bars (+-1 std over runs); thin and under the markers to keep focus
            target.errorbar(xs, ys, yerr=sds, fmt='none', ecolor=s['color'],
                            elinewidth=0.7, capsize=1.4, capthick=0.7, alpha=0.55,
                            zorder=z + 1)
            for x, y, r, _sd in pts:
                m = R2MARKER[r]
                target.plot([x], [y], marker=m, ms=MARKER_MS[m], ls='none',
                            color=s['color'], markeredgecolor='white',
                            markeredgewidth=0.5, zorder=z + 2)

    draw_curves(ax)

    ax.set_xscale('log')
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels([str(t) for t in XTICKS])
    ax.minorticks_off()
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.set_yticklabels([tick_text(t) for t in YTICKS])
    # 9pt base: mathtext sub/superscripts render at 0.7x, so 8pt would put them under the 6pt floor
    ax.set_ylabel('$F_{\\beta}^{x}$ on DIS-VD ↑', fontsize=9, color='#222',
                  labelpad=2)
    ax.set_xlabel('Per-Image Runtime (ms, Log Scale) ↓', fontsize=8, color='#222', labelpad=2)
    ax.tick_params(labelsize=7, labelcolor='#444', length=2.5, pad=2)
    ax.grid(True, axis='y', alpha=0.3, lw=0.5)

    # "Better" cue: label runs parallel to the shaft, offset to its upper side so it never overlaps it.
    head, tail = (9.4, .9355), (14.0, .9245)
    ax.annotate('', xy=head, xytext=tail,
                arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.3,
                                mutation_scale=11))
    (hx, hy), (tx, ty) = ax.transData.transform([head, tail])
    ang = math.degrees(math.atan2(ty - hy, tx - hx))
    nx, ny = -math.sin(math.radians(ang)), math.cos(math.radians(ang))
    mid = (math.sqrt(head[0] * tail[0]), 0.5 * (head[1] + tail[1]))   # log-x midpoint
    ax.annotate('Better', xy=mid, xytext=(6.0 * nx, 6.0 * ny), textcoords='offset points',
                fontsize=8, style='italic', color='#555555', ha='center', va='center',
                rotation=ang, rotation_mode='anchor')

    # Inset: magnified on both axes, so its tick labels sit inside the frame (they do not align with the main ticks).
    axins = ax.inset_axes(INSET_RECT)
    draw_curves(axins)
    axins.set_xscale('log')
    axins.set_xlim(*INSET_XLIM)
    axins.set_ylim(*INSET_YLIM)
    axins.set_xticks([t for t in XTICKS if INSET_XLIM[0] < t < INSET_XLIM[1]])
    axins.set_xticklabels([])
    axins.minorticks_off()
    axins.set_yticks(INSET_YTICKS)
    axins.set_yticklabels([])
    axins.tick_params(axis='x', direction='in', length=2.0, color=FRAME_COLOR)
    axins.tick_params(axis='y', length=0)
    axins.grid(True, axis='y', alpha=0.3, lw=0.5)
    for t in INSET_YTICKS:   # labels inside the frame so they cannot be read against the main y axis
        axins.text(0.012, t, tick_text(t), transform=axins.get_yaxis_transform(),
                   ha='left', va='center', fontsize=7, color='#444', zorder=6)
    for t in axins.get_xticks():
        axins.annotate(str(t), xy=(t, 0), xycoords=axins.get_xaxis_transform(), xytext=(0, 3.0),
                       textcoords='offset points', ha='center', va='bottom', fontsize=7, color='#444', zorder=6)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(0.7)
    axins.set_facecolor('white')
    ax.indicate_inset([INSET_XLIM[0], INSET_YLIM[0], INSET_XLIM[1] - INSET_XLIM[0],
                       INSET_YLIM[1] - INSET_YLIM[0]], edgecolor=ZOOM_COLOR, lw=0.5, alpha=1.0, zorder=1.5)
    # connectors: zoom box bottom corners -> inset top corners (main-axes fraction)
    box = (ax.transScale + ax.transLimits).transform([(INSET_XLIM[0], INSET_YLIM[0]), (INSET_XLIM[1], INSET_YLIM[0])])
    top = INSET_RECT[1] + INSET_RECT[3]
    for (bx, by), ix in zip(box, (INSET_RECT[0], INSET_RECT[0] + INSET_RECT[2])):
        ax.plot([bx, ix], [by, top], transform=ax.transAxes, color=ZOOM_COLOR, lw=0.5, zorder=1.5,
                gid='inset_connector')

    # Focal configuration: the shared 1024 anchor is the default full model.
    anchor = next((1000.0 / fps, y) for fps, y, r, _ in SYSTEMS['C']['pts'] if r == 1024)
    axins.annotate('Full model (default)', xy=anchor, xytext=(-12.0, 3.6),
                   textcoords='offset points', ha='right', va='center', fontsize=8,
                   color='#222', zorder=7,
                   arrowprops=dict(arrowstyle='-', color='#555555', lw=0.5, shrinkA=0, shrinkB=3))

    # Legend strip above the axes (frameless, 8 pt): rows 1-2 = regimes, row 3 = R markers.
    # Handle order (C, D, A, B) + column-major fill => row-wise reading order C, A / D, B.
    regime_handles = []
    for key in ('C', 'D', 'A', 'B'):
        s = SYSTEMS[key]
        line, = ax.plot([], [], color=s['color'], ls=s['ls'], lw=s['lw'],
                        label=s['label'])
        regime_handles.append(line)
    fig.legend(handles=regime_handles, loc='upper left', bbox_to_anchor=(0.02, 1.006),
               fontsize=8, ncol=2, columnspacing=0.6, handlelength=1.5,
               handletextpad=0.35, labelspacing=0.28, borderaxespad=0.0)

    res_handles = [plt.Line2D([], [], marker=m, ms=MARKER_MS[m], ls='none',
                              color='#444444', markeredgecolor='white',
                              markeredgewidth=0.5, label=f'{r}')
                   for r, m in R2MARKER.items()]
    res_legend = fig.legend(handles=res_handles, loc='upper left', bbox_to_anchor=(0.3, RES_ROW_TOP),
                            fontsize=8, ncol=4, columnspacing=0.9, handlelength=1.0,
                            handletextpad=0.3, borderaxespad=0.0)
    fig.canvas.draw()
    # the row title shares the legend's text centre line; the legend then starts at its right edge
    row_y = res_legend.get_texts()[0].get_window_extent()
    res_title = fig.text(0.03, 0.5 * (row_y.y0 + row_y.y1) / fig.bbox.height, 'Resolution $R$:',
                         fontsize=8, color='#222', va='center_baseline')
    fig.canvas.draw()
    res_legend.set_bbox_to_anchor((res_title.get_window_extent().x1 / fig.bbox.width - 0.005, RES_ROW_TOP),
                                  transform=fig.transFigure)
    # per-axis inset magnification = inset length / zoom-box length on the page (single source for INFO / caption)
    zb = ax.transData.transform([(INSET_XLIM[0], INSET_YLIM[0]), (INSET_XLIM[1], INSET_YLIM[1])])
    print(f'inset magnification: x {axins.bbox.width / (zb[1, 0] - zb[0, 0]):.3f}, '
          f'y {axins.bbox.height / (zb[1, 1] - zb[0, 1]):.3f}')

    for ext in ('pdf', 'png'):
        out = out_dir / f'fps_vs_maxfm.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')
    plt.close(fig)


if __name__ == '__main__':
    main()
