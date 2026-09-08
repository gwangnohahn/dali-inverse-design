"""Visualization candidates for the 6-D constrained problem (cgm6), SI.

(a) Constraint-margin view (exact, no projection distortion): distribution of
    g(x) = mean_i sin(2*pi*x_i) for every evaluated proposal, per method
    (10 seeds pooled), against the feasibility threshold tau = 0.24.
(b) PCA view (intuitive, projection caveat in caption): first two PCs fitted on
    the warm-start data (seed 43); background = local feasible fraction of
    200k uniform box samples (2D histogram); overlay warm-start points and the
    evaluated proposals of DALI and TuRBO.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problems_synthetic as SP
from run_so_experiments import DEFAULT_SEEDS

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12.5,
    "axes.linewidth": 1.1, "figure.facecolor": "white",
})
COLORS = {"DALIv2": "#1f77b4", "BO": "#ff7f0e", "TuRBO": "#9467bd",
          "GA": "#d62728", "Random": "#7f7f7f"}
LABELS = {"DALIv2": "DALI", "BO": "BO", "TuRBO": "TuRBO", "GA": "GA",
          "Random": "Random"}
TAU = SP.C2_TAU


def g_of(X):
    return np.sin(2 * np.pi * np.atleast_2d(X)).mean(axis=1)


def main(results="/home/claude/work/results", outdir="/home/claude/work/figs",
         dpi=200):
    prob = SP.ConstrainedGM6()
    methods = ["DALIv2", "BO", "TuRBO", "GA", "Random"]

    fig, ax = plt.subplots(1, 1, figsize=(8.4, 5.2))

    # ---------- constraint margin distributions ----------
    data = []
    for m in methods:
        gs = []
        for seed in DEFAULT_SEEDS:
            f = os.path.join(results, "track_C", f"{m}_cgm6_seed{seed}_proposals.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            X = df[[f"x{i}" for i in range(6)]].values
            gs.append(g_of(X))
        data.append(np.concatenate(gs))
    vp = ax.violinplot(data, positions=range(len(methods)), widths=0.75,
                       showmedians=True, showextrema=False)
    for body, m in zip(vp["bodies"], methods):
        body.set_facecolor(COLORS[m])
        body.set_alpha(0.75)
    vp["cmedians"].set_color("black")
    ax.axhline(TAU, color="#1a7a1a", lw=2.0, ls="--")
    ax.text(len(methods) - 0.45, TAU + 0.025, "feasibility threshold "
            r"$\tau=0.24$", color="#1a7a1a", fontsize=12, ha="right")
    ax.axhspan(TAU, 1.02, color="#2ca02c", alpha=0.07)
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods])
    ax.set_ylabel(r"Constraint value  $g(x)=\overline{\sin(2\pi x_i)}$")
    ax.set_title("cgm6 (6D): proposals vs. the hidden constraint\n(all 10 seeds pooled)", fontsize=14)
    ax.set_ylim(-1.02, 1.02)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for k, (m, d) in enumerate(zip(methods, data)):
        frac = (d < TAU).mean() * 100
        ax.text(k, -0.96, f"{frac:.0f}%\ninfeasible", ha="center", fontsize=10.5,
                color="0.2")

    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "FigS_cgm6_margin.png"), dpi=dpi,
                bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/work/results")
    ap.add_argument("--outdir", default="/home/claude/work/figs")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    main(a.results, a.outdir, a.dpi)
