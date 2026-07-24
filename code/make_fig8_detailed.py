"""Fig8 — DETAILED layout (original structure), LABEL/▦TABLE-CORRECTED, for comparison with
the simplified Delta-chart version (make_fig8.py).

Fixes vs the old PNG:
  - 'Full (v2)' -> 'DALI',  'v1' -> 'DALI (base)'   (manuscript convention)
  - schematic green boxes 'v2: ...' -> '...'(DALI modules);  title 'v2 modules' -> 'DALI modules'
  - table (f) corrected to the ACTUAL run config: Target sel. = Adaptive pi (60->90%),
    Batch sel. = Verifier+div.  (old said 'Top-pi%' / 'Unc.+div.', which mislabelled v2 as base)
Bars recomputed from raw CSVs (10 seeds).  Output: results/_fig8_compare/Fig8_detailed.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
from scipy.stats import mannwhitneyu

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.environ.get("FIG_OUT", os.path.join(RES, "_fig8_compare"))
os.makedirs(OUT, exist_ok=True)
SEEDS = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
HERO = "#1f77b4"
GREY = "#c4ccd4"
GREEN = "#2e7d32"
RED = "#c0392b"
NOMC_C, CCPP_C = "#4f9d8f", "#dba94e"   # dataset hero colours (match Fig5: NOMC teal, CCPP amber)


def finals(subdir, pat, ds):
    v = []
    for s in SEEDS:
        p = os.path.join(RES, subdir, pat.format(ds=ds, s=s))
        if os.path.exists(p):
            v.append(float(pd.read_csv(p).sort_values("iteration")["best_value"].iloc[-1]))
    return np.array(v)


def stars(p):
    # only significant marks; non-significant comparisons are left unmarked (note in caption)
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# data sources
COMP = [("DALI", "v2_final/so", "DALIv2_{ds}_seed{s}.csv"),
        ("No\ndiffusion", "ablation_components", "no_diffusion_{ds}_seed{s}.csv"),
        ("No\nselection", "ablation_components", "no_selection_{ds}_seed{s}.csv"),
        ("No perf.\nfilter", "ablation_components", "no_perf_filter_{ds}_seed{s}.csv")]
MOD = [("DALI\n(base)", "so_runs", "DALI_{ds}_seed{s}.csv"),
       ("Verifier\nonly", "v2_final/ablation", "V2verif_{ds}_seed{s}.csv"),
       ("Adapt.π\nonly", "v2_final/ablation", "V2pi_{ds}_seed{s}.csv"),
       ("DALI", "v2_final/so", "DALIv2_{ds}_seed{s}.csv")]


def bar_panel(ax, spec, ds, ylab, title, ref_idx, hero_color=HERO):
    means, sds, labs = [], [], []
    data = []
    for lab, sub, pat in spec:
        v = finals(sub, pat, ds)
        means.append(v.mean()); sds.append(v.std(ddof=1)); labs.append(lab); data.append(v)
    x = np.arange(len(spec))
    colors = [hero_color if (spec[i][0] == "DALI") else GREY for i in range(len(spec))]
    ax.bar(x, means, yerr=sds, color=colors, edgecolor="#333", linewidth=0.6,
           width=0.66, error_kw=dict(lw=1.0, ecolor="#444"), capsize=3, zorder=3)
    # significance vs reference
    ref = data[ref_idx]
    ymax = max(m + s for m, s in zip(means, sds))
    ymin = min(m - s for m, s in zip(means, sds))
    for i, v in enumerate(data):
        if i == ref_idx:
            continue
        p = mannwhitneyu(v, ref, alternative="two-sided")[1]
        st = stars(p)
        if not st:           # not significant -> leave unmarked
            continue
        ax.text(x[i], means[i] + sds[i] + 0.04 * (ymax - ymin), st, ha="center",
                va="bottom", fontsize=13, fontweight="bold", color=RED)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylabel(ylab, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(ymin - 0.10 * (ymax - ymin), ymax + 0.22 * (ymax - ymin))
    ax.grid(alpha=0.25, lw=0.6, axis="y"); ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5)


def rbox(ax, x, y, w, h, text, ec="#222", fc="white", tc="#222", fs=10, bold=True, lw=1.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                ec=ec, fc=fc, lw=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, zorder=4)


def ell(ax, x, y, text):
    ax.add_patch(Ellipse((x, y), 0.045, 0.16, ec="#3b6fb0", fc="#dbe7f5", lw=1.4, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=11, style="italic", zorder=4)


def arrow(ax, x0, x1, y, color="#222", lw=1.8):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=2)


def schematic(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    yc = 0.52
    # main boxes
    rbox(ax, 0.085, yc, 0.13, 0.26, "Target\nSampling (y′)")
    rbox(ax, 0.275, yc, 0.13, 0.26, "Performance\nFilter")
    ell(ax, 0.365, yc, "y")
    rbox(ax, 0.515, yc, 0.17, 0.26, "Conditional\nDiffusion Model\n$x\\sim p_\\theta(x|y)$", fs=9)
    ell(ax, 0.625, yc, "x")
    rbox(ax, 0.745, yc, 0.13, 0.26, "Comp./Cond.\nFilter")
    ell(ax, 0.835, yc, "x")
    rbox(ax, 0.93, yc, 0.115, 0.26, "Experiment", fc="#eeeeee")
    # forward arrows
    arrow(ax, 0.15, 0.21, yc); arrow(ax, 0.34, 0.345, yc); arrow(ax, 0.388, 0.43, yc)
    arrow(ax, 0.60, 0.605, yc); arrow(ax, 0.648, 0.68, yc); arrow(ax, 0.81, 0.815, yc)
    arrow(ax, 0.872, 0.872, yc)  # tiny into experiment (x ellipse adjacent)
    # loop back update (x,y)
    ax.annotate("", xy=(0.515, yc - 0.13), xytext=(0.93, yc - 0.13),
                arrowprops=dict(arrowstyle="-|>", color="#222", lw=1.8,
                                connectionstyle="arc3,rad=0"), zorder=1)
    ax.plot([0.93, 0.93], [yc - 0.13, yc - 0.13], color="#222")
    ax.text(0.72, yc - 0.20, "update (x, y)", ha="center", fontsize=9, style="italic", color="#555")
    # green DALI modules (above)
    rbox(ax, 0.275, yc + 0.34, 0.16, 0.16, "Adaptive π", ec=GREEN, tc=GREEN, fs=10, lw=1.6)
    rbox(ax, 0.745, yc + 0.34, 0.18, 0.16, "Verifier ensemble", ec=GREEN, tc=GREEN, fs=10, lw=1.6)
    ax.plot([0.275, 0.275], [yc + 0.13, yc + 0.26], ls=":", color=GREEN, lw=1.4)
    ax.plot([0.745, 0.745], [yc + 0.13, yc + 0.26], ls=":", color=GREEN, lw=1.4)
    # red ablations (below)
    rbox(ax, 0.275, yc - 0.40, 0.17, 0.17, "no_perf_filter:\nrandom targets", ec=RED, tc=RED, fs=9, lw=1.5)
    rbox(ax, 0.515, yc - 0.40, 0.18, 0.17, "no_diffusion:\nrandom (ignores y′)", ec=RED, tc=RED, fs=9, lw=1.5)
    rbox(ax, 0.745, yc - 0.40, 0.16, 0.17, "no_selection:\nrandom B", ec=RED, tc=RED, fs=9, lw=1.5)
    for xx in (0.275, 0.515, 0.745):
        arrow(ax, xx, xx, yc - 0.135, color=RED, lw=1.5)
    ax.set_title("(a) DALI cycle — ablated components (red) and DALI modules (green)",
                 fontsize=13, fontweight="bold", loc="left", x=0.02)


def design_table(ax, title, subtitle, header, rows, hi_cells):
    ax.axis("off")
    ax.text(0.0, 1.02, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12, fontweight="bold")
    ax.text(0.0, 0.95, subtitle, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, style="italic", color="#666666")
    tbl = ax.table(cellText=rows, colLabels=header, cellLoc="center", loc="center",
                   bbox=[0.0, 0.0, 1.0, 0.82])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
    HEAD = "#3d5a6c"; HI = "#fde7b0"   # header slate, highlight = soft amber (the changed knob)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dddddd"); cell.set_linewidth(0.8); cell.set_height(0.17)
        if r == 0:
            cell.set_facecolor(HEAD); cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white")
            if c == 0:
                cell.get_text().set_fontweight("bold")
            if (r - 1, c) in hi_cells:        # the knob(s) that differ from the reference
                cell.set_facecolor(HI); cell.get_text().set_fontweight("bold")
                cell.get_text().set_color("#7a4f00")


def main():
    fig = plt.figure(figsize=(15.5, 12.0), dpi=200)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 0.95], hspace=0.45, wspace=0.34)

    ax_s = fig.add_subplot(gs[0, :]); schematic(ax_s)

    bar_panel(fig.add_subplot(gs[1, 0]), COMP, "methane_conv", r"C$_2$ Yield (%)",
              "(b) Component — NOMC (vs DALI)", ref_idx=0, hero_color=NOMC_C)
    bar_panel(fig.add_subplot(gs[1, 1]), COMP, "power_plant", "Power (MW)",
              "(c) Component — CCPP (vs DALI)", ref_idx=0, hero_color=CCPP_C)
    bar_panel(fig.add_subplot(gs[1, 2]), MOD, "methane_conv", r"C$_2$ Yield (%)",
              "(d) DALI module — NOMC (vs base)", ref_idx=0, hero_color=NOMC_C)
    bar_panel(fig.add_subplot(gs[1, 3]), MOD, "power_plant", "Power (MW)",
              "(e) DALI module — CCPP (vs base)", ref_idx=0, hero_color=CCPP_C)

    # Shared mechanism vocabulary used IDENTICALLY in (f) and (g) so a reader meets each
    # term only once:  performance filter -> {adaptive π (60→90%) | fixed π (80%) | random}
    #                  condition selection -> {verifier + diversity | kNN + diversity | random}
    # (f) component ablation — columns = pipeline stages; each variant randomises ONE stage.
    f_header = ["Variant", "Performance filter", "Diffusion generator", "Condition selection"]
    f_rows = [["DALI (full)", "adaptive π (60→90%)", "conditional diffusion", "verifier + diversity"],
              ["No diffusion", "adaptive π (60→90%)", "uniform random", "verifier + diversity"],
              ["No selection", "adaptive π (60→90%)", "conditional diffusion", "random pick (B = 5)"],
              ["No perf. filter", "random targets", "conditional diffusion", "verifier + diversity"]]
    f_hi = {(1, 2), (2, 3), (3, 1)}
    design_table(fig.add_subplot(gs[2, :2]), "(f) Component ablation",
                 "each variant replaces one pipeline stage with a random baseline (highlighted)",
                 f_header, f_rows, f_hi)

    # (g) DALI module ablation — SAME two mechanism columns as (f); 2×2 of the two modules.
    g_header = ["Variant", "Performance filter", "Condition selection"]
    g_rows = [["DALI (base)", "fixed π (80%)", "kNN + diversity"],
              ["Verifier only", "fixed π (80%)", "verifier + diversity"],
              ["Adaptive π only", "adaptive π (60→90%)", "kNN + diversity"],
              ["DALI (full)", "adaptive π (60→90%)", "verifier + diversity"]]
    g_hi = {(1, 2), (2, 1), (3, 1), (3, 2)}   # cells that differ from DALI (base)
    design_table(fig.add_subplot(gs[2, 2:]), "(g) DALI module ablation",
                 "two modules toggled on from DALI (base) → DALI (full) (highlighted = differs from base)",
                 g_header, g_rows, g_hi)

    out = os.path.join(OUT, "Fig8_detailed.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
