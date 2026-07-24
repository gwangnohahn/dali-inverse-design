"""Clipping-bound sensitivity for DALI v2 (prompt B; reviewer-1 point 11).

Reviewer-1: clipping is a post-hoc hard constraint with no stated setting / sensitivity;
if the model truly learned the manifold, clipping should be unnecessary.

This sweeps the clip margin used on diffusion-generated conditions:
  (i)  0%   : clip to data min/max (current v2 default)
  (ii) 10%  : relax each dim's bound by +-10% of its data range
  (iii)20%  : +-20%
  (iv) none : no clipping at all

Built on the full DALI v2 SO loop (verifier ensemble + adaptive pi), reusing the exact
components from run_dali_v2.py (which is left untouched). Per cycle it also records the
fraction of generated candidates that hit the active clip bound (clipped_fraction).

Output: results/clipping/  CSV columns:
  clip_margin, dataset, seed, iteration, best_value, clipped_fraction, cycle_time_sec
summary.json: per clip setting final best / AUC (mean+-std).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.utils.data

from ml.model import FCNN, CondDiffu
from util.data import Dataset
from run_so_experiments import (
    DATASETS, COMMON, DEFAULT_SEEDS, objective_value, load_problem,
    warm_start_indices, auc_of,
)
from run_dali_v2 import (
    V2, adaptive_pi, greedy_select_v2, train_verifier_ensemble, verifier_predict,
)

device = torch.device("cpu")
MARGINS = ["0", "10", "20", "none"]


def clip_bounds(comp_all, margin):
    lo, hi = comp_all.min(axis=0), comp_all.max(axis=0)
    if margin == "none":
        return None, None
    frac = float(margin) / 100.0
    rng = hi - lo
    return lo - frac * rng, hi + frac * rng


def run_clip(ds_cfg, seed, comp_all, perf_all, oracle, trials, margin):
    np.random.seed(seed)
    torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    n_perf, n_cond = len(ds_cfg["perf_idx"]), len(ds_cfg["cond_idx"])
    clip_lb, clip_ub = clip_bounds(comp_all, margin)
    do_clip = clip_lb is not None

    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    pt, ct = perf_all[idx], comp_all[idx]
    xm, xs = pt.mean(0, keepdims=True), pt.std(0, keepdims=True) + 1e-8
    ym, ys = ct.mean(0, keepdims=True), ct.std(0, keepdims=True) + 1e-8
    ds = Dataset(torch.tensor((pt - xm) / xs, dtype=torch.float),
                 torch.tensor((ct - ym) / ys, dtype=torch.float), xm, xs, ym, ys)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    vstat = {"x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys}

    pred = FCNN(n_perf, n_cond, ds).to(device)
    op = torch.optim.AdamW(pred.parameters(), lr=5e-4, weight_decay=1e-6)
    lf = torch.nn.MSELoss()
    for _ in range(200):
        pred.fit(loader, op, lf)
    diffu = CondDiffu(n_perf, n_cond, num_steps=200, pred_model=pred, var_stat=vstat).to(device)
    odf = torch.optim.AdamW(diffu.parameters(), lr=5e-4, weight_decay=5e-6)
    for _ in range(200):
        diffu.fit(loader, odf)
    verifiers = []
    for i in range(V2["n_verifiers"]):
        torch.manual_seed(seed * 100 + i)
        m = FCNN(n_cond, n_perf, ds).to(device)
        verifiers.append((m, torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-6)))
    torch.manual_seed(seed)
    train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 200)

    best = max(objective_value(p, direction, weights) for p in pt)
    rows = []
    for c in range(trials):
        t0 = time.perf_counter()
        ptr = ds.x.numpy() * xs + xm
        lb, ub = ptr.min(0), ptr.max(0)
        targets = np.random.uniform(lb, ub, size=(COMMON["num_target_candidates"], n_perf))
        pi = adaptive_pi(c, trials)
        sc = np.array([objective_value(t, direction, weights) for t in targets])
        targets = targets[sc >= np.percentile(sc, pi)]
        if targets.shape[0] == 0:
            targets = np.random.uniform(lb, ub, size=(10, n_perf))

        allc, n_clipped, n_total = [], 0, 0
        for cx in targets:
            ct_t = torch.tensor((cx - xm) / xs, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                raw = (diffu.predict(ct_t).numpy()[0] * ys + ym)[0]
                n_total += 1
                if do_clip:
                    outside = np.any(raw < clip_lb) or np.any(raw > clip_ub)
                    if outside:
                        n_clipped += 1
                    raw = np.clip(raw, clip_lb, clip_ub)
                else:
                    # not clipped, but record whether it would exceed the 0%-margin bound
                    if np.any(raw < comp_all.min(0)) or np.any(raw > comp_all.max(0)):
                        n_clipped += 1
                allc.append(raw)
        allc = np.array(allc)
        clipped_fraction = n_clipped / max(1, n_total)
        cnorm = (allc - ym) / ys

        ep = verifier_predict(verifiers, torch.tensor(cnorm, dtype=torch.float32, device=device))
        eo = ((ep * xs + xm) * np.asarray(direction, float)) @ np.asarray(weights, float)
        P, U = eo.mean(0), eo.std(0)
        keep = np.argsort(-P)[:max(COMMON["batch_size"],
                                   int(np.ceil(cnorm.shape[0] * V2["verifier_keep_frac"])))]
        sl = greedy_select_v2(cnorm[keep], P[keep], U[keep], COMMON["batch_size"],
                              V2["w_perf"], COMMON["alpha_uncertainty"])
        sel = keep[sl]
        for li in sel:
            cr = allc[li]
            pp = oracle.predict(cr.reshape(1, -1))[0]
            best = max(best, objective_value(pp, direction, weights))
            ds.x = torch.cat([ds.x, torch.tensor((pp - xm) / xs, dtype=torch.float)], 0)
            ds.y = torch.cat([ds.y, torch.tensor((cr - ym) / ys, dtype=torch.float)], 0)
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(50):
            pred.fit(loader, op, lf)
        for _ in range(50):
            diffu.fit(loader, odf)
        train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 50)

        rows.append({"iteration": c + 1, "best_value": best,
                     "clipped_fraction": clipped_fraction,
                     "cycle_time_sec": time.perf_counter() - t0})
    return rows


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv,power_plant")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--margins", default=",".join(MARGINS))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/clipping")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    margins = [m for m in args.margins.split(",") if m]
    trials = args.trials
    os.makedirs(args.outdir, exist_ok=True)

    if not args.summary_only:
        problems = {ds: load_problem(DATASETS[ds]) for ds in datasets}
        for ds in datasets:
            comp, perf, oracle = problems[ds]
            for margin in margins:
                for seed in seeds:
                    tag = f"clip{margin}_{ds}_seed{seed}"
                    out_path = os.path.join(args.outdir, tag + ".csv")
                    if os.path.exists(out_path):
                        print(f"[skip] {tag}", flush=True)
                        continue
                    print(f"[run ] {tag} ...", flush=True)
                    rows = run_clip(DATASETS[ds], seed, comp, perf, oracle, trials, margin)
                    df = pd.DataFrame(rows)
                    df.insert(0, "clip_margin", margin)
                    df.insert(1, "dataset", ds)
                    df.insert(2, "seed", seed)
                    df = df[["clip_margin", "dataset", "seed", "iteration", "best_value",
                             "clipped_fraction", "cycle_time_sec"]]
                    df.to_csv(out_path, index=False)
                    print(f"       final best {rows[-1]['best_value']:.4f}, "
                          f"clip% c1={rows[0]['clipped_fraction']:.3f} "
                          f"c{trials}={rows[-1]['clipped_fraction']:.3f}", flush=True)

    build_summary(args.outdir, datasets, seeds, margins, trials)


def build_summary(outdir, datasets, seeds, margins, trials):
    summary = {"config": {**COMMON, "trials": trials, "seeds": seeds, "margins": margins},
               "results": {}}
    for ds in datasets:
        summary["results"][ds] = {}
        for margin in margins:
            finals, aucs, clip_c1, clip_last, curves = [], [], [], [], []
            for seed in seeds:
                p = os.path.join(outdir, f"clip{margin}_{ds}_seed{seed}.csv")
                if not os.path.exists(p):
                    continue
                df = pd.read_csv(p).sort_values("iteration")
                finals.append(float(df["best_value"].iloc[-1]))
                aucs.append(auc_of(df["best_value"].values))
                clip_c1.append(float(df["clipped_fraction"].iloc[0]))
                clip_last.append(float(df["clipped_fraction"].iloc[-1]))
                curves.append(df["clipped_fraction"].values)
            if not finals:
                continue
            n = len(finals)
            L = min(len(c) for c in curves)
            mean_clip_curve = np.mean([c[:L] for c in curves], axis=0).tolist()
            summary["results"][ds][f"clip_{margin}"] = {
                "n_seeds": n,
                "final_best_mean": float(np.mean(finals)),
                "final_best_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else 0.0,
                "clipped_frac_cycle1_mean": float(np.mean(clip_c1)),
                "clipped_frac_last_mean": float(np.mean(clip_last)),
                "mean_clipped_fraction_curve": mean_clip_curve,
            }
    out = os.path.join(outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
