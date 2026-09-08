"""Revision figures for the synthetic benchmark (Digital Discovery major revision).

Generates four figures matching the manuscript's Figure_final style (method colors,
panel letter labels, +/- sd bands, shared boxed legend, large fonts):

  FigR1_feasibility.png  : Track C cumulative constraint violations (headline, R3-3)
  FigR2_when_heatmap.png : Track B 3x3 when-to-use gap heatmaps (R3-2)
  FigR3_mechanism.png    : navigation-vs-refinement distance analysis (R2-1/R3-2)
  FigR4_trackA.png       : Track A convergence on standard functions (R2-2)

Inputs : results dir with track_A/track_B/track_C (+ summary.json)
Usage  : python make_revision_figs.py --results <dir> --outdir <dir> [--dpi 300]
Stats  : also writes revision_fig_stats.json with the numbers quoted in the text.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------- style (Fig 4)
COLORS = {
    "DALIv2":   "#1f77b4",
    "DALIbase": "#9ecae1",
    "BO":       "#ff7f0e",
    "TuRBO":    "#9467bd",
    "SAASBO":   "#2ca02c",
    "GA":       "#d62728",
    "Random":   "#7f7f7f",
}
LABELS = {"DALIv2": "DALI", "DALIbase": "DALI (base)", "BO": "BO", "TuRBO": "TuRBO",
          "SAASBO": "SAASBO", "GA": "GA", "Random": "Random"}
LW = {"DALIv2": 3.0}
plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13.5,
    "axes.linewidth": 1.1, "figure.facecolor": "white",
})


def panel_label(ax, letter, dx=-0.10, dy=1.06):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=19, fontweight="bold", va="bottom", ha="left")


def style_line(m):
    kw = dict(color=COLORS[m], lw=LW.get(m, 1.9), label=LABELS[m])
    if m == "DALIv2":
        kw.update(marker="o", markevery=2, ms=6, markerfacecolor="white",
                  markeredgecolor=COLORS[m], markeredgewidth=1.4, zorder=5)
    if m == "DALIbase":
        kw.update(ls="--")
    return kw


def load_runs(results, track, method, problem, col):
    """(n_seeds, n_iter) matrix of `col` per iteration."""
    rows = []
    for f in sorted(glob.glob(os.path.join(results, track, f"{method}_{problem}_seed*.csv"))):
        if "_proposals" in f:
            continue
        df = pd.read_csv(f).sort_values("iteration")
        rows.append(df[col].values)
    if not rows:
        return None
    L = min(len(r) for r in rows)
    return np.vstack([r[:L] for r in rows])


def band(ax, x, M, m, value_transform=None):
    mu, sd = M.mean(axis=0), M.std(axis=0, ddof=1)
    if value_transform:
        mu, sd = value_transform(mu), sd
    ax.plot(x, mu, **style_line(m))
    ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.13, lw=0)
    return mu


def shared_legend(fig, methods, y=-0.13, ncol=None):
    handles = [plt.Line2D([], [], **style_line(m)) for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(methods),
               bbox_to_anchor=(0.5, y), frameon=True, edgecolor="0.7",
               fancybox=True, borderpad=0.7, columnspacing=1.6)


STATS = {}


# ------------------------------------------------------------------ FigR1
def fig_r1(results, outdir, dpi):
    """Main-text Fig 10, 2x3. Top: cumulative violations (a,b) + method legend.
    Bottom: setup/behavior visuals -- (c) 2D Branin, (d) 6D PCA, (e) violins."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import problems_synthetic as SP
    from scipy.ndimage import gaussian_filter
    from matplotlib.patches import Circle

    methods = ["DALIv2", "BO", "TuRBO", "GA", "Random"]
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6),
                             gridspec_kw=dict(hspace=0.44, wspace=0.30))

    # ---- violation curves: (b) 2D top, (e) 6D bottom ----
    probs = [("cbranin2", "Constrained Branin (2D, disk)"),
             ("cgm6", "Constrained Gaussian mixture (6D)")]
    STATS["figR1_final_cum_violations"] = {}
    for ax, (prob, title), letter in zip([axes[0, 0], axes[1, 0]], probs, "ad"):
        STATS["figR1_final_cum_violations"][prob] = {}
        for m in methods:
            M = load_runs(results, "track_C", m, prob, "n_infeasible")
            C = np.cumsum(M, axis=1)
            x = (np.arange(C.shape[1]) + 1) * 5
            band(ax, x, C, m)
            STATS["figR1_final_cum_violations"][prob][m] = float(C[:, -1].mean())
        ax.set_title(title, fontsize=13.5)
        ax.set_xlabel("Oracle evaluations (n)")
        ax.set_ylabel("Cumulative infeasible proposals")
        ax.set_xlim(0, 100); ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.6)
        panel_label(ax, letter, dx=-0.13)
    # ---- (c) constraint-margin violins for the 2-D problem ----
    ax = axes[0, 2]
    cb2v = SP.ConstrainedBranin()
    vdata2 = []
    for m in methods:
        gs = []
        for f in sorted(glob.glob(os.path.join(results, "track_C",
                                               f"{m}_cbranin2_seed*_proposals.csv"))):
            dfp = pd.read_csv(f)
            Xp = dfp[["x0", "x1"]].values
            margin = np.sqrt(cb2v.R2) - np.linalg.norm(
                Xp - cb2v.CENTER[None, :], axis=1)
            gs.append(margin)
        vdata2.append(np.concatenate(gs))
    vp2 = ax.violinplot(vdata2, positions=range(len(methods)), widths=0.75,
                        showmedians=True, showextrema=False)
    for body, m in zip(vp2["bodies"], methods):
        body.set_facecolor(COLORS[m]); body.set_alpha(0.75)
    vp2["cmedians"].set_color("black")
    ax.axhline(0.0, color="#1a7a1a", lw=2.0, ls="--")
    ymax2 = max(v.max() for v in vdata2) * 1.06
    ymin2 = min(v.min() for v in vdata2) * 1.06
    ax.axhspan(0.0, ymax2, color="#2ca02c", alpha=0.07)
    ax.text(len(methods) - 0.45, 0.0 + 0.03 * (ymax2 - ymin2),
            "feasibility boundary", color="#1a7a1a", fontsize=12, ha="right")
    ax.set_ylim(ymin2, ymax2)
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods],
                  fontsize=11.5)
    ax.set_ylabel("Constraint margin $m(x)$")
    ax.set_title("2-D problem: proposals vs. constraint", fontsize=13.5)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for k, d in enumerate(vdata2):
        ax.text(k, ymin2 + 0.045 * (ymax2 - ymin2),
                f"{(d < 0).mean()*100:.0f}%\ninfeasible", ha="center",
                fontsize=10, color="0.2")
    panel_label(ax, "c", dx=-0.15, dy=1.06)

    # ---- (b) 2D setup: disk-constrained Branin (TOP MIDDLE) ----
    ax = axes[0, 1]
    cb2 = SP.ConstrainedBranin()
    xs = np.linspace(-5, 10, 320); ys = np.linspace(0, 15, 320)
    GX, GY = np.meshgrid(xs, ys)
    Z = cb2.evaluate(np.stack([GX.ravel(), GY.ravel()], axis=1)).reshape(GX.shape)
    ax.contour(GX, GY, np.log10(Z + 1), levels=10, colors="0.55",
               linewidths=0.7, alpha=0.8)
    ax.add_patch(Circle(cb2.CENTER, np.sqrt(cb2.R2), facecolor="#2ca02c",
                        alpha=0.13, edgecolor="#2ca02c", lw=2.0, zorder=1,
                        label="feasible region (hidden)"))
    X0, _ = cb2.warm_start(43)
    ax.scatter(X0[:, 0], X0[:, 1], s=9, c="0.45", alpha=0.55, lw=0,
               label="warm-start data (feasible only)")
    opt = np.array([[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]])
    ax.scatter(opt[:, 0], opt[:, 1], marker="*", s=170, c="black", alpha=0.65,
               zorder=4, label="unconstrained optima (infeasible)")
    for m, mk, sz in (("TuRBO", "^", 30), ("DALIv2", "o", 26)):
        df = pd.read_csv(os.path.join(results, "track_C",
                                      f"{m}_cbranin2_seed43_proposals.csv"))
        feas_m = df["feasible"].values.astype(bool)
        ax.scatter(df["x0"][feas_m], df["x1"][feas_m], marker=mk, s=sz,
                   c=COLORS[m], edgecolors="white", linewidths=0.4, alpha=0.9,
                   zorder=5, label=f"{LABELS[m]} proposals")
        ax.scatter(df["x0"][~feas_m], df["x1"][~feas_m], marker=mk, s=sz + 4,
                   c=COLORS[m], edgecolors="#d62728", linewidths=1.4,
                   alpha=0.95, zorder=6)
    h_inf = plt.Line2D([], [], marker="s", ls="", markersize=7,
                       markerfacecolor="0.75", markeredgecolor="#d62728",
                       markeredgewidth=1.4, label="red outline = infeasible")
    hs, ls_ = ax.get_legend_handles_labels()
    hs.append(h_inf); ls_.append(h_inf.get_label())
    ax.set_xlim(-5, 10); ax.set_ylim(0, 15)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.legend(hs, ls_, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
              fontsize=9.4, framealpha=0.95, handletextpad=0.35,
              borderpad=0.45, columnspacing=0.8)
    panel_label(ax, "b", dx=-0.16, dy=1.01)

    # ---- (d) 6D setup: PCA projection (BOTTOM MIDDLE) ----
    ax = axes[1, 1]
    cg = SP.ConstrainedGM6()
    Xw, _ = cg.warm_start(43)
    mu, sd = Xw.mean(0), Xw.std(0) + 1e-12
    Zw = (Xw - mu) / sd
    _, _, Vt = np.linalg.svd(Zw - Zw.mean(0), full_matrices=False)
    P2 = Vt[:2].T

    def proj(X):
        return ((X - mu) / sd - Zw.mean(0)) @ P2

    rng = np.random.RandomState(0)
    Xu = rng.rand(1_000_000, 6)
    Pu = proj(Xu)
    feas_u = cg.feasible(Xu).astype(float)
    H_all, xe, ye = np.histogram2d(Pu[:, 0], Pu[:, 1], bins=70)
    H_f, _, _ = np.histogram2d(Pu[:, 0], Pu[:, 1], bins=[xe, ye], weights=feas_u)
    with np.errstate(invalid="ignore", divide="ignore"):
        fr = np.where(H_all > 40, H_f / np.maximum(H_all, 1), np.nan)
    pm = ax.pcolormesh(xe, ye, fr.T, cmap="Greens", vmin=0, vmax=1.0, alpha=0.75)
    cbar = fig.colorbar(pm, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("local feasible fraction", fontsize=11)
    cbar.ax.tick_params(labelsize=10)
    ax.scatter(*proj(Xw).T, s=8, c="0.35", alpha=0.5, lw=0,
               label="warm-start (feasible)")
    df = pd.read_csv(os.path.join(results, "track_C",
                                  "TuRBO_cgm6_seed43_proposals.csv"))
    X = df[[f"x{i}" for i in range(6)]].values
    feas = df["feasible"].values.astype(bool)
    ax.scatter(*proj(X[feas]).T, marker="^", s=30, c=COLORS["TuRBO"],
               edgecolors="white", linewidths=0.4, alpha=0.9, zorder=5,
               label="TuRBO proposals")
    ax.scatter(*proj(X[~feas]).T, marker="^", s=34, c=COLORS["TuRBO"],
               edgecolors="#d62728", linewidths=1.4, alpha=0.95, zorder=6)
    df = pd.read_csv(os.path.join(results, "track_C",
                                  "DALIv2_cgm6_seed43_proposals.csv"))
    X = df[[f"x{i}" for i in range(6)]].values
    ax.scatter(*proj(X).T, marker="o", s=26, c=COLORS["DALIv2"],
               edgecolors="white", linewidths=0.4, alpha=0.9, zorder=5,
               label="DALI proposals")
    c0p = proj(cg.c0[None, :])[0]
    ax.scatter([c0p[0]], [c0p[1]], marker="*", s=170, c="black",
               alpha=0.7, zorder=6, label="global optimum (feasible)")
    h_inf2 = plt.Line2D([], [], marker="s", ls="", markersize=7,
                        markerfacecolor="0.75", markeredgecolor="#d62728",
                        markeredgewidth=1.4, label="red outline = infeasible")
    hs2, ls2 = ax.get_legend_handles_labels()
    hs2.append(h_inf2); ls2.append(h_inf2.get_label())
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(hs2, ls2, loc="lower center", bbox_to_anchor=(0.55, 1.005),
              ncol=2, fontsize=8.8, framealpha=0.95, handletextpad=0.3,
              borderpad=0.4, columnspacing=0.5)
    panel_label(ax, "e", dx=-0.24, dy=1.01)

    # ---- (e) constraint-value violins (6D, exact; BOTTOM RIGHT) ----
    ax = axes[1, 2]
    TAU = SP.C2_TAU
    vdata = []
    for m in methods:
        gs = []
        for f in sorted(glob.glob(os.path.join(results, "track_C",
                                               f"{m}_cgm6_seed*_proposals.csv"))):
            dfp = pd.read_csv(f)
            Xp = dfp[[f"x{i}" for i in range(6)]].values
            gs.append(np.sin(2 * np.pi * Xp).mean(axis=1) - TAU)
        vdata.append(np.concatenate(gs))
    vp = ax.violinplot(vdata, positions=range(len(methods)), widths=0.75,
                       showmedians=True, showextrema=False)
    for body, m in zip(vp["bodies"], methods):
        body.set_facecolor(COLORS[m]); body.set_alpha(0.75)
    vp["cmedians"].set_color("black")
    ax.axhline(0.0, color="#1a7a1a", lw=2.0, ls="--")
    ax.text(len(methods) - 0.45, 0.04, "feasibility boundary",
            color="#1a7a1a", fontsize=12, ha="right")
    ax.axhspan(0.0, 1.02 - TAU, color="#2ca02c", alpha=0.07)
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods],
                  fontsize=11.5)
    ax.set_ylabel("Constraint margin $m(x)$")
    ax.set_title("6-D problem: proposals vs. constraint", fontsize=13.5)
    ax.set_ylim(-1.02 - TAU, 1.02 - TAU)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for k, d in enumerate(vdata):
        ax.text(k, -1.02 - TAU + 0.09, f"{(d < 0).mean()*100:.0f}%\ninfeasible",
                ha="center", fontsize=10, color="0.2")
    panel_label(ax, "f", dx=-0.16, dy=1.06)

    fig.suptitle("Constraint compliance under an unknown feasibility constraint",
                 fontsize=17, fontweight="bold", y=1.005)
    shared_legend(fig, methods, y=-0.045)
    fig.savefig(os.path.join(outdir, "FigR1_feasibility.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ FigR2
def fig_r2(results, outdir, dpi):
    summ = json.load(open(os.path.join(results, "track_B", "summary.json")))
    spars = ["broad", "mid", "sparse"]
    covs = ["cin", "ctail", "cout"]
    # manuscript terminology: in-support / tail / out-of-support (of the
    # warm-start distribution); details go in the caption, not the axis
    cov_lab = ["in-support", "tail", "out-of-\nsupport"]
    sp_lab = ["broad", "mid", "sparse"]

    def grid_vs(other):
        G = np.zeros((3, 3))
        P = np.zeros((3, 3))
        for i, cov in enumerate(covs):
            for j, sp in enumerate(spars):
                prob = f"gm6_{sp}_{cov}"
                r = summ["results"][prob]
                G[i, j] = r["DALIv2"]["final_best_f_mean"] - r[other]["final_best_f_mean"]
                P[i, j] = summ["dali_vs_baselines"][prob][other]["p_holm"]
        return G, P

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6))
    vmax = 0.45
    for ax, other, letter, ttl in zip(
            axes, ["TuRBO", "Random"], "ab",
            ["DALI $-$ TuRBO\n(strongest baseline)", "DALI $-$ Random\n "]):
        G, P = grid_vs(other)
        im = ax.imshow(G, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for i in range(3):
            for j in range(3):
                star = "*" if P[i, j] < 0.05 else ""
                ax.text(j, i, f"{G[i,j]:+.2f}{star}", ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color="black")
        ax.set_xticks(range(3), sp_lab)
        ax.set_yticks(range(3), cov_lab, fontsize=13)
        ax.set_xlabel("Optimum-region sparsity")
        ax.set_title(ttl, fontsize=14)
        panel_label(ax, letter, dx=-0.36 if letter == "a" else -0.30, dy=1.02)
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
        cb.set_label("$\\Delta$ final best $f$", fontsize=12)
        cb.ax.tick_params(labelsize=11)
    fig.suptitle("When does generate-then-filter help? "
                 "(+ red = DALI worse; * Holm-adj. $p<0.05$)", fontsize=15.5,
                 fontweight="bold", y=1.04)
    fig.text(0.02, 0.5, "Warm-start coverage", rotation=90,
             va="center", ha="center", fontsize=14)
    fig.tight_layout(rect=(0.05, 0, 1, 0.97))
    fig.savefig(os.path.join(outdir, "FigR2_when_heatmap.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)
    STATS["figR2_gap_vs_turbo"] = {f"gm6_{sp}_{cov}":
        float(summ["results"][f"gm6_{sp}_{cov}"]["DALIv2"]["final_best_f_mean"]
              - summ["results"][f"gm6_{sp}_{cov}"]["TuRBO"]["final_best_f_mean"])
        for sp in spars for cov in covs}


# ------------------------------------------------------------------ FigR3
def fig_r3(results, outdir, dpi):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import problems_synthetic as SP
    prob = SP.GaussianMixture6("mid", "cin")
    c0 = prob.c0
    methods = ["DALIv2", "BO", "TuRBO", "GA", "Random"]
    seeds = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]

    def per_seed_curves(m):
        d_run, knn_run = [], []
        for seed in seeds:
            f = os.path.join(results, "track_B", f"{m}_gm6_mid_cin_seed{seed}_proposals.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            X = df[[f"x{i}" for i in range(6)]].values
            it = df["iteration"].values
            X0, _ = prob.warm_start(seed)
            d_c0 = np.linalg.norm(X - c0[None, :], axis=1)
            # kNN5 distance to the warm-start set
            D = np.linalg.norm(X[:, None, :] - X0[None, :, :], axis=2)
            knn5 = np.sort(D, axis=1)[:, :5].mean(axis=1)
            n_it = it.max()
            dmin_run, knn_cy = [], []
            best = np.inf
            for t in range(1, n_it + 1):
                sel = it == t
                best = min(best, d_c0[sel].min())
                dmin_run.append(best)          # running min distance to optimum
                knn_cy.append(knn5[sel].mean())  # per-cycle mean data-distance
            d_run.append(dmin_run)
            knn_run.append(knn_cy)
        return np.array(d_run), np.array(knn_run)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    STATS["figR3_gm6_mid_cin"] = {}
    for m in methods:
        D, K = per_seed_curves(m)
        x = (np.arange(D.shape[1]) + 1) * 5
        mu = D.mean(axis=0)
        axes[0].plot(x, mu, **style_line(m))
        axes[0].fill_between(x, np.quantile(D, 0.25, axis=0),
                             np.quantile(D, 0.75, axis=0),
                             color=COLORS[m], alpha=0.13, lw=0)
        mu_k = K.mean(axis=0)
        axes[1].plot(x, mu_k, **style_line(m))
        axes[1].fill_between(x, np.quantile(K, 0.25, axis=0),
                             np.quantile(K, 0.75, axis=0),
                             color=COLORS[m], alpha=0.13, lw=0)
        STATS["figR3_gm6_mid_cin"][m] = {
            "final_min_dist_to_optimum": float(mu[-1]),
            "mean_knn5_dist_to_warmstart": float(K.mean()),
        }
    axes[0].set_yscale("log")
    axes[0].axhline(prob.s0, color="0.4", ls=":", lw=1.4)
    axes[0].text(2, prob.s0 * 1.15, "peak width $s_0$", fontsize=12, color="0.25")
    axes[0].set_xlabel("Oracle evaluations (n)")
    axes[0].set_ylabel("Distance to optimum")  # details: caption
    axes[0].set_title("Navigation: how close do proposals get?", fontsize=14)
    axes[1].set_xlabel("Oracle evaluations (n)")
    axes[1].set_ylabel("Distance to data (kNN$_5$)")  # details: caption
    axes[1].set_title("In-distribution behavior of proposals", fontsize=14)
    for ax, letter in zip(axes, "ab"):
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0, 100)
        panel_label(ax, letter)
    fig.suptitle("Mechanism on gm6-mid/c-in: DALI navigates near the optimum "
                 "but lacks final local refinement", fontsize=15.5,
                 fontweight="bold", y=1.02)
    shared_legend(fig, methods)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "FigR3_mechanism.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ FigR4
def fig_r4(results, outdir, dpi):
    methods = ["DALIv2", "DALIbase", "BO", "TuRBO", "SAASBO", "GA", "Random"]
    probs = [("branin2", "Branin (2D)"), ("ackley6", "Ackley (6D)"),
             ("rastrigin6", "Rastrigin (6D)"), ("hartmann6", "Hartmann (6D)"),
             ("levy10", "Levy (10D)")]
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2))
    axes = axes.ravel()
    for k, ((prob, title), letter) in enumerate(zip(probs, "abcde")):
        ax = axes[k]
        for m in methods:
            M = load_runs(results, "track_A", m, prob, "best_f")
            if M is None:
                continue
            x = (np.arange(M.shape[1]) + 1) * 5
            band(ax, x, M, m)
        ax.set_title(title, fontsize=14.5)
        ax.set_xlabel("Oracle evaluations (n)")
        ax.set_ylabel("Best objective $f$ ($\\downarrow$)")
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.25, lw=0.6)
        panel_label(ax, letter)
    axes[5].axis("off")
    handles = [plt.Line2D([], [], **style_line(m)) for m in methods]
    axes[5].legend(handles=handles, loc="center", frameon=True, edgecolor="0.7",
                   fancybox=True, borderpad=1.0, fontsize=15, labelspacing=1.0)
    fig.suptitle("Standard analytical benchmark functions (Track A, "
                 "mean $\\pm$ s.d., 10 seeds)", fontsize=17, fontweight="bold",
                 y=1.00)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "FigR4_trackA.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- FigS_LE (SI, diagnostic)
LE_COLORS = {"DALIv2": "#1f77b4", "DALIv2LE": "#17becf",
             "LEonly": "#8c564b", "TuRBO": "#9467bd"}
LE_LABELS = {"DALIv2": "DALI", "DALIv2LE": "DALI + LE",
             "LEonly": "LE only (control)", "TuRBO": "TuRBO (ref.)"}


def _final_stats(results, track, method, problem):
    fs, viol = [], []
    for f in sorted(glob.glob(os.path.join(results, track,
                                           f"{method}_{problem}_seed*.csv"))):
        if "_proposals" in f:
            continue
        df = pd.read_csv(f).sort_values("iteration")
        fs.append(float(df["best_f"].iloc[-1]))
        viol.append(int(df["n_infeasible"].sum()))
    return (np.mean(fs), np.std(fs, ddof=1), np.mean(viol)) if fs else None


def fig_s_le(results, outdir, dpi):
    methods = ["DALIv2", "DALIv2LE", "LEonly", "TuRBO"]
    track_of = {"DALIv2": {"B": "track_B", "C": "track_C"},
                "TuRBO": {"B": "track_B", "C": "track_C"},
                "DALIv2LE": {"B": "track_B_LE", "C": "track_C_LE"},
                "LEonly": {"B": "track_B_LE", "C": "track_C_LE"}}
    covs, spars = ["cin", "ctail", "cout"], ["broad", "mid", "sparse"]
    cov_lab = {"cin": "in-support", "ctail": "tail", "cout": "out-of-support"}

    fig = plt.figure(figsize=(16.6, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 1, 1], wspace=0.28)

    # (a) Track B: grouped bars over 9 configs
    ax = fig.add_subplot(gs[0])
    probs = [f"gm6_{sp}_{cov}" for cov in covs for sp in spars]
    W = 0.19
    for k, m in enumerate(methods):
        mus, sds = [], []
        for p in probs:
            st = _final_stats(results, track_of[m]["B"], m, p)
            mus.append(st[0]); sds.append(st[1])
        x = np.arange(9) + (k - 1.5) * W
        ax.bar(x, mus, W, yerr=sds, color=LE_COLORS[m], label=LE_LABELS[m],
               error_kw=dict(lw=1.0, capsize=2), edgecolor="white", lw=0.4)
    ax.axhline(-1.0, color="0.35", ls=":", lw=1.3)
    ax.text(0.1, -1.06, "global optimum", fontsize=11, color="0.3", ha="left")
    ax.set_xticks(range(9), spars * 3, fontsize=12)
    for gx in (2.5, 5.5):
        ax.axvline(gx, color="0.75", lw=0.9)
    for cx, cov in zip((1, 4, 7), covs):
        ax.text(cx, -1.33, cov_lab[cov], ha="center", fontsize=13,
                fontweight="bold", color="0.2")
    ax.set_ylim(-1.18, 0.0)
    ax.set_ylabel("Final best $f$ ($\\downarrow$)")
    ax.set_title("Track B: effect of a local-exploitation (LE) stage", fontsize=14)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    panel_label(ax, "a", dx=-0.075)
    handles = [plt.Rectangle((0, 0), 1, 1, color=LE_COLORS[m]) for m in methods]
    fig.legend(handles, [LE_LABELS[m] for m in methods], loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.17), frameon=True,
               edgecolor="0.7", fancybox=True, fontsize=13)

    # (b)(c) Track C: best_f bars with violation annotations
    for gi, (prob, title, letter) in enumerate(
            [("cbranin2", "Constr. Branin", "b"),
             ("cgm6", "Constr. multimodal Gaussian (6D)", "c")]):
        ax = fig.add_subplot(gs[gi + 1])
        for k, m in enumerate(methods):
            st = _final_stats(results, track_of[m]["C"], m, prob)
            ax.bar(k, st[0], 0.62, yerr=st[1], color=LE_COLORS[m],
                   error_kw=dict(lw=1.0, capsize=3))
            ymax = st[0] + st[1]
            off = 0.06 * (abs(st[0]) + 1)
            ax.text(k, ymax + off if st[0] > 0 else off * 0.3,
                    f"viol.\n{st[2]:.1f}", ha="center", fontsize=11,
                    color="0.15")
        if prob == "cbranin2":
            ax.set_ylim(0, 4.1)
        ax.set_xticks(range(4), [LE_LABELS[m].replace(" (control)", "")
                                 .replace(" (ref.)", "") for m in methods],
                      fontsize=10.5, rotation=20)
        ax.set_ylabel("Final best $f$ ($\\downarrow$)")
        ax.set_title(f"Track C: {title}", fontsize=14)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        if prob == "cgm6":
            ax.set_ylim(-1.12, 0.28)
        panel_label(ax, letter, dx=-0.30)
    fig.suptitle("SI diagnostic: adding local exploitation closes the Track B gap; "
                 "violations stay near zero (Track C)", fontsize=15,
                 fontweight="bold", y=1.03)
    fig.savefig(os.path.join(outdir, "FigS_LE_diagnostic.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------- Fig10 (main text, composite)
def fig_main_composite(results, outdir, dpi):
    """One main-text figure answering R3-2/R3-3: (a) when DALI trails (heatmap),
    (b) why (navigation vs refinement), (c) what it is good at (violations)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import problems_synthetic as SP

    fig = plt.figure(figsize=(17.4, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.25], wspace=0.34)

    # (a) heatmap DALI - TuRBO
    summ = json.load(open(os.path.join(results, "track_B", "summary.json")))
    spars, covs = ["broad", "mid", "sparse"], ["cin", "ctail", "cout"]
    cov_lab = ["in-support", "tail", "out-of-\nsupport"]
    G = np.zeros((3, 3)); P = np.zeros((3, 3))
    for i, cov in enumerate(covs):
        for j, sp in enumerate(spars):
            prob = f"gm6_{sp}_{cov}"
            r = summ["results"][prob]
            G[i, j] = r["DALIv2"]["final_best_f_mean"] - r["TuRBO"]["final_best_f_mean"]
            P[i, j] = summ["dali_vs_baselines"][prob]["TuRBO"]["p_holm"]
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(G, cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    for i in range(3):
        for j in range(3):
            star = "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"+{G[i,j]:.2f}{star}", ha="center", va="center",
                    fontsize=13, fontweight="bold")
    ax.set_xticks(range(3), spars)
    ax.set_yticks(range(3), cov_lab, fontsize=12)
    ax.set_xlabel("Optimum-region sparsity")
    ax.set_ylabel("Warm-start coverage")
    ax.set_title("Gap to TuRBO ($\\Delta$ final best $f$)", fontsize=14)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    cb.ax.tick_params(labelsize=10)
    panel_label(ax, "a", dx=-0.42, dy=1.03)

    # (b) navigation distance (gm6_mid_cin)
    prob = SP.GaussianMixture6("mid", "cin")
    methods = ["DALIv2", "BO", "TuRBO", "GA", "Random"]
    seeds = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
    ax = fig.add_subplot(gs[1])
    for m in methods:
        d_run = []
        for seed in seeds:
            f = os.path.join(results, "track_B",
                             f"{m}_gm6_mid_cin_seed{seed}_proposals.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            X = df[[f"x{i}" for i in range(6)]].values
            it = df["iteration"].values
            d_c0 = np.linalg.norm(X - prob.c0[None, :], axis=1)
            best, cur = np.inf, []
            for t in range(1, it.max() + 1):
                best = min(best, d_c0[it == t].min())
                cur.append(best)
            d_run.append(cur)
        D = np.array(d_run)
        x = (np.arange(D.shape[1]) + 1) * 5
        ax.plot(x, D.mean(axis=0), **style_line(m))
        ax.fill_between(x, np.quantile(D, 0.25, axis=0),
                        np.quantile(D, 0.75, axis=0), color=COLORS[m],
                        alpha=0.13, lw=0)
    ax.set_yscale("log")
    ax.axhline(prob.s0, color="0.4", ls=":", lw=1.4)
    ax.text(2, prob.s0 * 1.18, "peak width $s_0$", fontsize=11.5, color="0.25")
    ax.set_xlabel("Oracle evaluations (n)")
    ax.set_ylabel("Distance to optimum")
    ax.set_title("Navigation vs. final refinement", fontsize=14)
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.25, lw=0.6)
    panel_label(ax, "b", dx=-0.17, dy=1.03)

    # (c) cumulative violations (cgm6)
    ax = fig.add_subplot(gs[2])
    for m in methods:
        M = load_runs(results, "track_C", m, "cgm6", "n_infeasible")
        C = np.cumsum(M, axis=1)
        x = (np.arange(C.shape[1]) + 1) * 5
        band(ax, x, C, m)
    ax.set_xlabel("Oracle evaluations (n)")
    ax.set_ylabel("Cumulative infeasible proposals")
    ax.set_title("Unknown-constraint compliance", fontsize=14)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, lw=0.6)
    panel_label(ax, "c", dx=-0.17, dy=1.03)

    shared_legend(fig, methods, y=-0.10)
    fig.savefig(os.path.join(outdir, "Fig10_characterization.png"), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results/synthetic_benchmark")
    ap.add_argument("--outdir", default="../manuscript/Figure_revision")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    fig_r1(args.results, args.outdir, args.dpi)
    fig_r2(args.results, args.outdir, args.dpi)
    fig_r3(args.results, args.outdir, args.dpi)
    fig_r4(args.results, args.outdir, args.dpi)
    fig_s_le(args.results, args.outdir, args.dpi)
    fig_main_composite(args.results, args.outdir, args.dpi)
    with open(os.path.join(args.outdir, "revision_fig_stats.json"), "w") as f:
        json.dump(STATS, f, indent=2)
    print("done:", os.listdir(args.outdir))


if __name__ == "__main__":
    main()
