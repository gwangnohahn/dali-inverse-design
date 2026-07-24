"""MOO clip on/off: nHV comparison to rebut Fig S8 ("clipping raises nHV").

Part B of the clipping SI task. Runs DALI v2 MOO with clipping REMOVED (do_clip=False)
on steel_fatigue + methane_conv x 5 seeds, then compares against the existing clip-ON
results in results/v2_final/moo (same 5 seeds) using union-normalized nHV.

Reuses run_dali_moo_v2.run_dali_moo_v2 with the new backward-compatible do_clip flag
(clip-ON results are NOT re-run; reused from v2_final/moo). Writes only to results/clipping_moo/.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

from run_so_experiments import DATASETS, COMMON, load_problem
from run_moo_baselines import (
    MOO_PROBLEMS, make_metric_context, to_min_space, pareto_front_idx, hypervolume_3d_grid,
)
from run_dali_moo_v2 import run_dali_moo_v2

MOO_SEEDS = [43, 77, 777, 34, 1004]
REF_EPS = 1e-6


def union_nhv_table(noclip_dir, clipon_dir, datasets, seeds):
    """Union-normalized nHV per (dataset, setting) from *_points.csv files."""
    out = {}
    for ds in datasets:
        od, odir = MOO_PROBLEMS[ds]["obj_dims"], MOO_PROBLEMS[ds]["obj_dirs"]
        sources = {"clip": (clipon_dir, "DALIv2_{ds}_seed{s}_points.csv"),
                   "noclip": (noclip_dir, "noclip_{ds}_seed{s}_points.csv")}
        per = {k: {} for k in sources}
        union = []
        for k, (base, pat) in sources.items():
            for s in seeds:
                p = os.path.join(base, pat.format(ds=ds, s=s))
                if not os.path.exists(p):
                    continue
                pts = pd.read_csv(p).values
                if len(pts):
                    per[k][s] = pts
                    union.append(pts)
        if not union:
            continue
        Um = to_min_space(np.vstack(union), od, odir)
        mins, maxs = Um.min(0), Um.max(0)
        denom = np.maximum(maxs - mins, 1e-12)
        ref_norm = (maxs + REF_EPS - mins) / denom

        def nhv(pp):
            Xn = (to_min_space(pp, od, odir) - mins) / denom
            P = Xn[pareto_front_idx(Xn)]
            P = P[np.all(P <= ref_norm, axis=1)]
            return 0.0 if P.shape[0] == 0 else hypervolume_3d_grid(P, ref_norm)

        def psize(pp):
            Xn = (to_min_space(pp, od, odir) - mins) / denom
            return len(pareto_front_idx(Xn))

        out[ds] = {}
        finals = {}
        for k in sources:
            vals = [nhv(per[k][s]) for s in seeds if s in per[k]]
            ps = [psize(per[k][s]) for s in seeds if s in per[k]]
            if not vals:
                continue
            finals[k] = vals
            out[ds][k] = {
                "n_seeds": len(vals),
                "nhv_union_mean": float(np.mean(vals)),
                "nhv_union_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "pareto_size_mean": float(np.mean(ps)),
                "nhv_per_seed": {str(seeds[i]): float(v) for i, v in enumerate(vals)},
            }
        if "clip" in finals and "noclip" in finals and len(finals["clip"]) == len(finals["noclip"]):
            try:
                U, p = mannwhitneyu(finals["clip"], finals["noclip"], alternative="two-sided")
                out[ds]["clip_vs_noclip_mannwhitney"] = {
                    "p_two_sided": float(p),
                    "clip_mean": float(np.mean(finals["clip"])),
                    "noclip_mean": float(np.mean(finals["noclip"])),
                }
            except ValueError as e:
                out[ds]["clip_vs_noclip_mannwhitney"] = {"error": str(e)}
    return out


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv")
    ap.add_argument("--seeds", default=",".join(map(str, MOO_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/clipping_moo")
    ap.add_argument("--clipon-dir", default="../results/v2_final/moo")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    os.makedirs(args.outdir, exist_ok=True)

    if not args.summary_only:
        for ds in datasets:
            comp, perf, oracle = load_problem(DATASETS[ds])
            ctx = make_metric_context(perf, MOO_PROBLEMS[ds]["obj_dims"], MOO_PROBLEMS[ds]["obj_dirs"])
            for seed in seeds:
                tag = f"noclip_{ds}_seed{seed}"
                out_path = os.path.join(args.outdir, tag + ".csv")
                if os.path.exists(out_path):
                    print(f"[skip] {tag}", flush=True)
                    continue
                print(f"[run ] {tag} (clip OFF) ...", flush=True)
                rows, proposed = run_dali_moo_v2(ds, DATASETS[ds], MOO_PROBLEMS[ds], seed,
                                                 comp, perf, oracle, args.trials, ctx,
                                                 do_clip=False)
                df = pd.DataFrame(rows)
                df.insert(0, "method", "DALIv2_noclip"); df.insert(1, "dataset", ds)
                df.insert(2, "seed", seed)
                df.to_csv(out_path, index=False)
                pd.DataFrame(proposed, columns=[f"perf_{i}" for i in range(proposed.shape[1])]
                             ).to_csv(os.path.join(args.outdir, tag + "_points.csv"), index=False)
                print(f"       final nHV(fixed) {rows[-1]['best_value']:.4f}, |P| {rows[-1]['n_pareto']}",
                      flush=True)

    table = union_nhv_table(args.outdir, args.clipon_dir, datasets, seeds)
    summary = {"note": "union-normalized nHV (clip-ON points reused from v2_final/moo); "
                       "rebuts Fig S8 claim that clipping inflates nHV.",
               "seeds": seeds, "results": table}
    out = os.path.join(args.outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
