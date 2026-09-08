"""R2-1 density analysis on the three emulator datasets (SI figure).

Question (Referee 2, point 1): does learning the data distribution bias DALI's
search toward high-density regions, making rare-but-high-performing designs
unreachable?

Analysis (per dataset, 10 seeds, v2_logx proposal logs):
  * Normalize condition space per seed by the warm-start mean/std (z-space).
  * kNN5 distance to the warm-start set for four groups:
      - warm-start points themselves (leave-one-out)  -> the data's own density scale
      - the REMAINING dataset points (not in warm start) -> natural in-distribution ref.
      - DALI proposals (all 100 per run)
      - uniform random points in the data bounding box  -> out-of-distribution ref.
  * "Rare but high-performing" check: kNN5 distance of the proposal that achieved
    each run's BEST objective, compared to the median proposal -- if the best
    found designs sit at ABOVE-median distance, DALI does reach the sparse tail
    of the distribution rather than only its mode.

Output: FigS_density.png + density_stats.json
Usage:  python make_density_fig.py --logx <v2_logx dir> --outdir <dir> [--dpi 300]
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

from run_so_experiments import DATASETS, DEFAULT_SEEDS, warm_start_indices, \
    objective_value

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
    "xtick.labelsize": 12.5, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.linewidth": 1.1, "figure.facecolor": "white",
})

DS_TITLE = {"steel_fatigue": "SFS (steel fatigue)",
            "methane_conv": "NOMC (methane conversion)",
            "power_plant": "CCPP (power plant)"}
GROUPS = ["warm-start\n(self)", "held-out\ndata", "DALI\nproposals", "uniform\nrandom"]
G_COLORS = ["#9ecae1", "#6baed6", "#1f77b4", "#bbbbbb"]


def knn5(X, ref, exclude_self=False):
    D = np.linalg.norm(X[:, None, :] - ref[None, :, :], axis=2)
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    return np.sort(D, axis=1)[:, :5].mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logx", default="../results/v2_logx")
    ap.add_argument("--outdir", default="../manuscript/Figure_revision")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rng = np.random.RandomState(0)
    stats = {}
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    for ax, (ds_name, ds_cfg) in zip(axes, DATASETS.items()):
        df = pd.read_excel(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        ds_cfg["file"]))
        comp_all = df.iloc[:, ds_cfg["cond_idx"]].values.astype(float)
        lb, ub = comp_all.min(axis=0), comp_all.max(axis=0)

        vals = {g: [] for g in range(4)}
        best_pct = []  # percentile of best proposal's distance among proposals
        for seed in DEFAULT_SEEDS:
            f = os.path.join(args.logx, f"DALIv2_{ds_name}_seed{seed}_proposals.csv")
            if not os.path.exists(f):
                continue
            prop = pd.read_csv(f)
            n_cond = len(ds_cfg["cond_idx"])
            Xp = prop[[f"cond_{j}" for j in range(n_cond)]].values
            perf = prop[[c for c in prop.columns if c.startswith("perf_")]].values
            obj = np.array([objective_value(p, ds_cfg["direction"], ds_cfg["weights"])
                            for p in perf])

            idx = warm_start_indices(comp_all.shape[0], 200, seed)
            W = comp_all[idx]
            mask = np.ones(comp_all.shape[0], bool)
            mask[idx] = False
            H = comp_all[mask]
            U = lb + rng.rand(200, n_cond) * (ub - lb)

            mu = W.mean(axis=0, keepdims=True)
            sd = W.std(axis=0, keepdims=True) + 1e-8
            z = lambda A: (A - mu) / sd

            d_self = knn5(z(W), z(W), exclude_self=True)
            d_held = knn5(z(H), z(W)) if H.shape[0] >= 5 else np.array([])
            d_prop = knn5(z(Xp), z(W))
            d_unif = knn5(z(U), z(W))
            for g, d in enumerate([d_self, d_held, d_prop, d_unif]):
                vals[g].append(d)
            # rare-but-good check
            best_d = d_prop[np.argmax(obj)]
            best_pct.append(float((d_prop < best_d).mean() * 100))

        data = [np.concatenate(vals[g]) for g in range(4)]
        bp = ax.boxplot(data, positions=range(4), widths=0.55, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black", lw=1.6))
        for patch, c in zip(bp["boxes"], G_COLORS):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)
        ax.set_xticks(range(4), GROUPS, fontsize=11.5)
        ax.set_ylabel("Distance to data (kNN$_5$, z-space)" if ds_name == "steel_fatigue"
                      else "")
        ax.set_title(DS_TITLE[ds_name], fontsize=14)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        for letter, a in zip("abc", axes):
            pass
        stats[ds_name] = {
            "median_knn5": {GROUPS[g].replace("\n", " "): float(np.median(data[g]))
                            for g in range(4)},
            "best_proposal_distance_percentile_mean": float(np.mean(best_pct)),
            "best_proposal_distance_percentile_per_seed": best_pct,
        }
    for letter, a in zip("abc", axes):
        a.text(-0.10, 1.06, f"({letter})", transform=a.transAxes, fontsize=19,
               fontweight="bold", va="bottom")
    fig.suptitle("Where do DALI's proposals live? kNN$_5$ distance to the "
                 "warm-start data (10 seeds pooled)", fontsize=15.5,
                 fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "FigS_density.png"), dpi=args.dpi,
                bbox_inches="tight")
    with open(os.path.join(args.outdir, "density_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: {"median": v["median_knn5"],
                          "best_pct": round(v["best_proposal_distance_percentile_mean"], 1)}
                      for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
