"""SI figure: warm-start size sensitivity on the two constrained problems.

2x2: rows = problems (cbranin2 top, cgm6 bottom); columns = [cumulative
violations vs N, final best f vs N]. Lines: DALI, DALI+LE (mean +- s.d.,
10 seeds). Dashed grey line on violation panels = lowest baseline count at
N=200 (GA 8.5 on cbranin2, TuRBO 30.1 on cgm6).
"""

import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.linewidth": 1.1, "figure.facecolor": "white",
})

COLORS = {"DALIv2": "#1f77b4", "DALIv2LE": "#17becf"}
LABELS = {"DALIv2": "DALI", "DALIv2LE": "DALI + LE"}
NS = [20, 50, 100, 200]
GRID = {
    ("DALIv2", 20): "track_C_warm20", ("DALIv2", 50): "track_C_warm50",
    ("DALIv2", 100): "track_C_warm100", ("DALIv2", 200): "track_C",
    ("DALIv2LE", 20): "track_C_LE_warm20", ("DALIv2LE", 50): "track_C_LE_warm50",
    ("DALIv2LE", 100): "track_C_LE_warm100", ("DALIv2LE", 200): "track_C_LE",
}
BASELINE_MIN = {"cbranin2": (8.5, "lowest baseline (GA, N = 200)"),
                "cgm6": (30.1, "lowest baseline (N = 200)")}
BASELINE_BEST_F = {"cbranin2": (1.485, "best baseline (BO, N = 200)"),
                   "cgm6": (-1.000, "best baseline (TuRBO, N = 200)")}
PROB_TITLE = {"cbranin2": "Constr. Branin (2D)",
              "cgm6": "Constr. Gaussian mixture (6D)"}


def stats(results, track, method, prob):
    fs, viol = [], []
    for f in sorted(glob.glob(os.path.join(results, track,
                                           f"{method}_{prob}_seed*.csv"))):
        if "_proposals" in f:
            continue
        df = pd.read_csv(f).sort_values("iteration")
        fs.append(float(df["best_f"].iloc[-1]))
        viol.append(int(df["n_infeasible"].sum()))
    return np.array(fs), np.array(viol)


def main(results="/home/claude/work/results", outdir="/home/claude/work/figs_ws",
         dpi=300):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))

    for r, prob in enumerate(["cbranin2", "cgm6"]):
        ax_v, ax_f = axes[r, 0], axes[r, 1]
        for m in ["DALIv2", "DALIv2LE"]:
            vm, vs, fm, fs_ = [], [], [], []
            for N in NS:
                f_arr, v_arr = stats(results, GRID[(m, N)], m, prob)
                vm.append(v_arr.mean()); vs.append(v_arr.std())
                fm.append(f_arr.mean()); fs_.append(f_arr.std())
            for ax, mu, sd in [(ax_v, vm, vs), (ax_f, fm, fs_)]:
                ax.errorbar(NS, mu, yerr=sd, color=COLORS[m], label=LABELS[m],
                            marker="o", ms=6, lw=2.0, capsize=3,
                            elinewidth=1.1)
        # baseline reference lines only; labels left to manual annotation
        b, blab = BASELINE_MIN[prob]
        ax_v.axhline(b, color="0.4", ls="--", lw=1.4)
        bf, bflab = BASELINE_BEST_F[prob]
        ax_f.axhline(bf, color="0.4", ls="--", lw=1.4)
        if prob == "cgm6":
            ax_f.set_ylim(-1.045, None)
        for ax in (ax_v, ax_f):
            ax.set_xscale("log")
            ax.set_xticks(NS, [str(n) for n in NS])
            ax.minorticks_off()
            ax.set_xlabel("Warm-start size $N$" if r == 1 else "")
            ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax_v.set_ylabel(f"{PROB_TITLE[prob]}\nCumulative infeasible proposals")
        ax_f.set_ylabel("Final best $f$ ($\\downarrow$)")
        ax_v.set_ylim(bottom=-0.5)

    for letter, ax in zip("abcd", axes.ravel()):
        ax.text(-0.16, 1.04, f"({letter})", transform=ax.transAxes,
                fontsize=19, fontweight="bold", va="bottom")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.035), frameon=True, edgecolor="0.7",
               fancybox=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "FigS_warmstart.png"), dpi=dpi,
                bbox_inches="tight")
    print("saved", os.path.join(outdir, "FigS_warmstart.png"))


if __name__ == "__main__":
    main()
