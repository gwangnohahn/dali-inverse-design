"""Fig8 (redesigned): unified ablation contribution chart.

Every ablation variant is expressed as the change in final performance when ONE piece is
removed from full DALI:  Delta = mean(variant) - mean(DALI full).  Negative Delta = removing
the piece HURTS -> the piece contributes; positive Delta = removing it helps (piece not
beneficial on that problem). Two panels (NOMC, CCPP), horizontal bars, significance vs DALI
(Mann-Whitney). Replaces the old dense 7-panel Fig8. All values are raw (10 seeds).

Sources (all 10 seeds):
  DALI (full v2): results/v2_final/so/DALIv2
  - Diffusion / - Condition filter / - Performance filter : results/ablation_components
  - Verifier(->kNN) = V2pi ;  - Adaptive pi(->fixed) = V2verif : results/v2_final/ablation
  - Both v2 modules (= DALI base, v1) : results/so_runs/DALI
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.environ.get("FIG_OUT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "manuscript", "figures", "main")))
os.makedirs(OUT, exist_ok=True)
SEEDS = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
TEAL, AMBER = "#4f9d8f", "#dba94e"

# (label, results-subdir, filename pattern, group)
VARIANTS = [
    ("− Diffusion generator",        "ablation_components", "no_diffusion_{ds}_seed{s}.csv",   "Pipeline stage"),
    ("− Condition filter",            "ablation_components", "no_selection_{ds}_seed{s}.csv",   "Pipeline stage"),
    ("− Performance filter",          "ablation_components", "no_perf_filter_{ds}_seed{s}.csv", "Pipeline stage"),
    ("− Verifier  (→ kNN unc.)",      "v2_final/ablation",   "V2pi_{ds}_seed{s}.csv",           "v2 module"),
    ("− Adaptive π  (→ fixed 80)",    "v2_final/ablation",   "V2verif_{ds}_seed{s}.csv",        "v2 module"),
    ("− Both v2 modules  (= base)",   "so_runs",             "DALI_{ds}_seed{s}.csv",           "v2 module"),
]
DSETS = [("NOMC", "methane_conv", r"$\Delta$ C$_2$ yield (%)  vs DALI"),
         ("CCPP", "power_plant", r"$\Delta$ power (MW)  vs DALI")]


def finals(subdir, pat, ds):
    v = []
    for s in SEEDS:
        p = os.path.join(RES, subdir, pat.format(ds=ds, s=s))
        if os.path.exists(p):
            v.append(float(pd.read_csv(p).sort_values("iteration")["best_value"].iloc[-1]))
    return np.array(v)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.3), dpi=300)
    n = len(VARIANTS)
    ypos = np.arange(n)[::-1]   # first variant at top

    for ax, (short, ds, xlab) in zip(axes, DSETS):
        full = finals("v2_final/so", "DALIv2_{ds}_seed{s}.csv", ds)
        deltas, sems, labels, colors, ann = [], [], [], [], []
        for (lab, sub, pat, grp) in VARIANTS:
            v = finals(sub, pat, ds)
            d = v.mean() - full.mean()
            sem = np.sqrt(v.var(ddof=1) / len(v) + full.var(ddof=1) / len(full))
            p = mannwhitneyu(v, full, alternative="two-sided")[1]
            deltas.append(d); sems.append(sem); labels.append(lab)
            colors.append(TEAL if d < 0 else AMBER)
            ann.append(stars(p))
        ax.barh(ypos, deltas, xerr=sems, color=colors, edgecolor="#444444", linewidth=0.5,
                height=0.62, error_kw=dict(lw=0.9, ecolor="#666666"), zorder=3)
        ax.axvline(0, color="#333333", lw=1.4, zorder=4)
        # significance stars at bar tips
        xr = max(abs(min(deltas)), abs(max(deltas)))
        for yp, d, st in zip(ypos, deltas, ann):
            if st:
                ax.text(d + np.sign(d) * 0.04 * xr, yp, st, va="center",
                        ha="left" if d >= 0 else "right", fontsize=12, fontweight="bold",
                        color="#333333")
        # group separator between pipeline (top 3) and module (bottom 3)
        ax.axhline(2.5, color="#cccccc", lw=0.8, ls=":", zorder=1)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=11.5)
        ax.set_xlabel(xlab, fontsize=12.5)
        ax.set_title(f"({'ab'[DSETS.index((short, ds, xlab))]}) {short}",
                     fontsize=14, fontweight="bold")
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.25, lw=0.6, axis="x")
        ax.margins(x=0.18)
        ax.set_axisbelow(True)

    # group labels (right edge of each panel, near the dotted separator)
    for ax in axes:
        ax.text(1.005, 0.83, "pipeline\nstage", transform=ax.transAxes, ha="left",
                va="center", fontsize=9, color="#999999")
        ax.text(1.005, 0.30, "v2\nmodule", transform=ax.transAxes, ha="left",
                va="center", fontsize=9, color="#999999")
    # shared legend (color meaning) + 0-line note
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=TEAL, edgecolor="#444", label="removing it lowers performance (piece helps DALI)"),
               Patch(facecolor=AMBER, edgecolor="#444", label="removing it raises performance (piece not beneficial)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Ablation: performance change when each piece is removed from DALI "
                 "(0 = full DALI; ✱ Mann–Whitney vs DALI, 10 seeds)",
                 fontsize=12.5, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    out = os.path.join(OUT, "Fig8_ablation.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
