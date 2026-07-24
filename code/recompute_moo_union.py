"""Union-normalized final nHV for all MOO methods (prompt 7, experiment 2).

The per-method runners normalize nHV with FIXED dataset-derived bounds, which can let
nHV exceed 1 when the oracle extrapolates beyond the dataset range. Here we re-normalize
using the UNION of all proposed points across every method (DALIv2, DALI v1, qNEHVI,
NSGA-II), so all nHV values share one [0,1]^k box and stay <= 1, enabling a fair table.

Reads the *_points.csv dumps each MOO runner saved. Writes
results/v2_final/moo/moo_union_summary.json.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from run_so_experiments import DATASETS, load_problem
from run_moo_baselines import MOO_PROBLEMS, to_min_space, pareto_front_idx, hypervolume_3d_grid

SEEDS = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
REF_EPS = 1e-6

# method label -> (dir, points-file pattern)
SOURCES = {
    "DALIv2": ("../results/v2_final/moo", "DALIv2_{ds}_seed{s}_points.csv"),
    "DALI_v1": ("../results/moo_runs", "DALI_{ds}_seed{s}_points.csv"),
    "qNEHVI": ("../results/baselines", "qNEHVI_{ds}_seed{s}_points.csv"),
    "NSGA2": ("../results/baselines", "NSGA2_{ds}_seed{s}_points.csv"),
}


def load_points(base, pat, ds, s):
    p = os.path.join(base, pat.format(ds=ds, s=s))
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    return df.values  # (n_evals, perf_dim)


def main():
    out = {"note": "nHV normalized over the union of all methods' proposed points "
                   "(per dataset); min-space 3D grid n=40; ref point = union max + eps.",
           "results": {}, "pairwise_mannwhitney": {}}

    for ds in MOO_PROBLEMS:
        obj_dims = MOO_PROBLEMS[ds]["obj_dims"]
        obj_dirs = MOO_PROBLEMS[ds]["obj_dirs"]

        # gather union of all points across methods+seeds
        per_method_seed = {}
        union = []
        for method, (base, pat) in SOURCES.items():
            per_method_seed[method] = {}
            for s in SEEDS:
                pts = load_points(base, pat, ds, s)
                if pts is None or len(pts) == 0:
                    continue
                per_method_seed[method][s] = pts
                union.append(pts)
        if not union:
            continue
        union_perf = np.vstack(union)
        U_min = to_min_space(union_perf, obj_dims, obj_dirs)
        mins = U_min.min(axis=0)
        maxs = U_min.max(axis=0)
        denom = np.maximum(maxs - mins, 1e-12)
        ref_min = maxs + REF_EPS
        ref_norm = (ref_min - mins) / denom

        def nhv_union(perf_pts):
            Xm = to_min_space(perf_pts, obj_dims, obj_dirs)
            Xn = (Xm - mins) / denom
            P = Xn[pareto_front_idx(Xn)]
            P = P[np.all(P <= ref_norm, axis=1)]
            if P.shape[0] == 0:
                return 0.0
            return hypervolume_3d_grid(P, ref_norm)

        out["results"][ds] = {}
        finals_by_method = {}
        for method in SOURCES:
            vals = []
            for s in SEEDS:
                if s in per_method_seed[method]:
                    vals.append(nhv_union(per_method_seed[method][s]))
            if not vals:
                continue
            n = len(vals)
            finals_by_method[method] = vals
            out["results"][ds][method] = {
                "n_seeds": n,
                "nhv_union_mean": float(np.mean(vals)),
                "nhv_union_std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
                "nhv_per_seed": {str(SEEDS[i]): float(v) for i, v in enumerate(vals)},
            }

        # DALIv2 vs each other method
        out["pairwise_mannwhitney"][ds] = {}
        a = finals_by_method.get("DALIv2")
        if a:
            for method, b in finals_by_method.items():
                if method == "DALIv2" or not b or len(b) != len(a):
                    continue
                try:
                    Ust, p = mannwhitneyu(a, b, alternative="two-sided")
                    out["pairwise_mannwhitney"][ds][method] = {
                        "p_two_sided": float(p),
                        "daliv2_mean": float(np.mean(a)), f"{method}_mean": float(np.mean(b)),
                    }
                except ValueError as e:
                    out["pairwise_mannwhitney"][ds][method] = {"error": str(e)}

    os.makedirs("../results/v2_final/moo", exist_ok=True)
    path = "../results/v2_final/moo/moo_union_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[union] wrote {path}", flush=True)
    for ds in out["results"]:
        print(f"== {ds} (union-normalized nHV) ==")
        for m, st in out["results"][ds].items():
            print(f"   {m:8s} {st['nhv_union_mean']:.4f} ± {st['nhv_union_std']:.4f} (n={st['n_seeds']})")


if __name__ == "__main__":
    main()
