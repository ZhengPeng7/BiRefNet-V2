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
full_model_default pool (N=5, .9316); B_1024 = loo_wo_inward_reference (N=4, .9170)
— the same wave's no-IR training at 1024. Accuracy = DIS-VD maxFm, per-run-top2
mean (this figure's protocol; recompute via tools/dis_stats_core.py --agg top2).
FPS = local RTX 5090, bf16 autocast, bs1, no torch.compile, warmup5 + 30 timed
(2026-07; architecture unchanged since, so the axis remains valid).

Layout: slim single-column panel (~3.5"), log-scale per-image-runtime axis (ms =
1000/FPS; full-model anchor at the slow/right end), per-point resolution annotation.
Saved PDF pinned to figsize so LaTeX renders 1:1. Fonts: body 8 pt, tick/annotation
7 pt. Output: tools/vis_res/fps_vs_maxfm.{pdf,png}
"""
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


# ── Data: (fps, DIS-VD maxFm, swept R, std) per system; R=1024 = shared anchor of A/C/D ──
# Encoding: COLOR (+ line style) = regime; MARKER SHAPE = swept resolution R.
# std = ddof=1 std of the per-run-top2 values across the N runs of each point
# (N=4 swept points; anchors: full pool N=5, no-IR pool N=4). Source:
# exps/exps_now/figres_wave2_n2/RESULTS.md (merged two-wave stats, 2026-08-09).
SYSTEMS = {
    'C': dict(color='#B64342', ls='-',  lw=1.7,
              label='input == IR input == $R$',
              pts=[(18.02, .9316, 1024, .0022), (32.56, .9239, 768, .0028), (63.36, .9131, 512, .0013), (88.53, .9018, 384, .0022)]),
    'A': dict(color='#2E8B94', ls='--', lw=1.4,
              label='input == $R$,  IR input == 1024',
              pts=[(18.02, .9316, 1024, .0022), (24.63, .9240, 768, .0036), (30.95, .9191, 512, .0031), (33.48, .9151, 384, .0005)]),
    'D': dict(color='#D98A2B', ls='-.', lw=1.4,
              label='input == 1024,  IR input == $R$',
              pts=[(18.02, .9316, 1024, .0022), (21.51, .9275, 768, .0011), (25.30, .9239, 512, .0033), (26.41, .9160, 384, .0030)]),
    'B': dict(color='#8A8F96', ls=':',  lw=1.3,
              label='input == $R$,  IR off  (floor)',
              pts=[(25.72, .9170, 1024, .0039), (46.37, .9076, 768, .0028), (84.93, .8854, 512, .0017), (112.47, .8634, 384, .0028)]),
}

R2MARKER = {1024: 'o', 768: 'D', 512: 's', 384: '^'}
MARKER_MS = {'o': 5.0, 'D': 4.3, 's': 4.5, '^': 4.8}   # visually equalized sizes

# x-axis = per-image runtime in ms (= 1000 / FPS); the pts store measured FPS.
XLIM = (8.0, 63.0)
XTICKS = [10, 20, 30, 50]
YLIM = (0.855, 0.940)
YTICKS = [0.86, 0.88, 0.90, 0.92, 0.94]

# Zoom inset over the congested near-anchor region (bottom-right dead space):
# A/C/D converge onto the shared 1024 anchor within this window.
INSET_RECT = (0.44, 0.12, 0.54, 0.40)    # axes fraction (x0, y0, w, h); y0 clears the main x-axis for the inset tick labels
INSET_XLIM = (28.0, 59.5)
INSET_YLIM = (0.9115, 0.9345)



def main():
    out_dir = Path(__file__).parent / 'vis_res'
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.5, 3.174))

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
    ax.set_yticklabels([f'{t:.2f}' for t in YTICKS])
    # 9pt base: mathtext sub/superscripts render at 0.7x, so 8pt would put them under the 6pt floor
    ax.set_ylabel('$F_{\\beta}^{x}$ on DIS-VD', fontsize=9, color='#222', labelpad=2)
    ax.set_xlabel('Runtime (ms/image, log scale)', fontsize=8, color='#222', labelpad=2)
    ax.tick_params(labelsize=7, labelcolor='#444', length=2.5, pad=2)
    ax.grid(True, axis='y', alpha=0.3, lw=0.5)

    # "Better" direction cue in the empty upper-left region (standard trade-off cue).
    ax.annotate('', xy=(9.4, .9355), xytext=(14.0, .9245),
                arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.3,
                                mutation_scale=11))
    ax.text(11.5, .9265, 'Better', fontsize=8, style='italic', color='#555555',
            ha='center', va='center', rotation=24)

    # Zoom inset filling the bottom-right dead space: magnifies the congested
    # near-anchor region where A/C/D converge (decoupled vs reverse near-symmetry).
    axins = ax.inset_axes(INSET_RECT)
    draw_curves(axins)
    axins.set_xscale('log')
    axins.set_xlim(*INSET_XLIM)
    axins.set_ylim(*INSET_YLIM)
    axins.set_xticks([30, 40, 50])
    axins.set_xticklabels(['30', '40', '50'])
    axins.minorticks_off()
    axins.set_yticks([0.92, 0.93])
    axins.set_yticklabels(['0.92', '0.93'])
    axins.tick_params(labelsize=7, labelcolor='#666', length=2.0, pad=1.5)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_color('#999999')
        sp.set_linewidth(0.7)
    axins.set_facecolor('white')
    ax.indicate_inset_zoom(axins, edgecolor='#999999', lw=0.7, alpha=0.9)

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
    fig.text(0.03, 0.8420, '$R$:', fontsize=8, color='#222')
    fig.legend(handles=res_handles, loc='upper left', bbox_to_anchor=(0.075, 0.8721),
               fontsize=8, ncol=4, columnspacing=0.9, handlelength=1.0,
               handletextpad=0.3, borderaxespad=0.0)

    # left pinned so the 9pt y-label clears the canvas edge (0.120 still clips it)
    fig.subplots_adjust(top=0.7921, bottom=0.0953, left=0.130, right=0.985)

    for ext in ('pdf', 'png'):
        out = out_dir / f'fps_vs_maxfm.{ext}'
        plt.savefig(out, dpi=300)
        print(f'Saved {out}')
    plt.close(fig)


if __name__ == '__main__':
    main()
