"""Component ablation: diffusion generator vs filters (prompt C; reviewer-1 point 6).

Separate from results/v2_final/ablation (which split the v2 MODULES: verifier vs adaptive pi).
Here we ablate the three PIPELINE STAGES of DALI v2, one at a time:

  (a) full           : diffusion generation + performance filter + comp/cond selection filter
                       -> reuses results/v2_final/so (DALIv2_<ds>_seed<seed>.csv)
  (b) no_diffusion   : replace diffusion generation with uniform random sampling inside the
                       clip bounds; keep both filters. Tests the generator's net contribution.
                       (diffusion train/sample skipped -> much faster; time recorded.)
  (c) no_selection   : keep diffusion + performance filter, but pick B candidates at RANDOM
                       (no verifier perf score / uncertainty / diversity).
  (d) no_perf_filter : drop the percentile (adaptive-pi) cut on targets. To isolate the
                       FILTERING CRITERION from the candidate COUNT, we keep the SAME number
                       of targets the percentile filter would retain but choose them at random
                       instead of by performance. Keeps diffusion + selection.

All variants are built on full DALI v2 (verifier + adaptive pi) and only the ablated stage
changes. Datasets methane_conv + power_plant, seeds 10, warm start 200, 20 cycles, B=5.

Output: results/ablation_components/  CSV columns:
  variant, dataset, seed, iteration, best_value, cycle_time_sec
summary.json: per-variant final best / AUC (mean+-std) and full-vs-variant p-values.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.utils.data
from scipy.stats import mannwhitneyu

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

# variant -> (gen_mode, perf_filter, selection)
VARIANTS = {
    "full":           ("diffusion", True,  "verifier"),
    "no_diffusion":   ("random",    True,  "verifier"),
    "no_selection":   ("diffusion", True,  "random"),
    "no_perf_filter": ("diffusion", False, "verifier"),
}


def run_variant(ds_cfg, seed, comp_all, perf_all, oracle, trials, gen_mode, perf_filter, selection):
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 999)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    n_perf, n_cond = len(ds_cfg["perf_idx"]), len(ds_cfg["cond_idx"])
    clip_lb, clip_ub = comp_all.min(0), comp_all.max(0)

    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    pt, ct = perf_all[idx], comp_all[idx]
    xm, xs = pt.mean(0, keepdims=True), pt.std(0, keepdims=True) + 1e-8
    ym, ys = ct.mean(0, keepdims=True), ct.std(0, keepdims=True) + 1e-8
    ds = Dataset(torch.tensor((pt - xm) / xs, dtype=torch.float),
                 torch.tensor((ct - ym) / ys, dtype=torch.float), xm, xs, ym, ys)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    vstat = {"x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys}

    need_diffu = (gen_mode == "diffusion")
    need_verifier = (selection == "verifier")

    pred = diffu = odf = None
    if need_diffu:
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
    if need_verifier:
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
        sc = np.array([objective_value(t, direction, weights) for t in targets])
        pi = adaptive_pi(c, trials)
        if perf_filter:
            kept = targets[sc >= np.percentile(sc, pi)]
        else:
            # same count as the percentile would keep, but chosen at random (criterion ablation)
            k = max(1, int(round(targets.shape[0] * (1.0 - pi / 100.0))))
            kept = targets[rng.choice(targets.shape[0], k, replace=False)]
        if kept.shape[0] == 0:
            kept = targets[:10]

        n_each = COMMON["num_comp_samples"]
        if gen_mode == "diffusion":
            allc = []
            for cx in kept:
                ct_t = torch.tensor((cx - xm) / xs, dtype=torch.float32).reshape(1, -1)
                for _ in range(n_each):
                    allc.append(np.clip((diffu.predict(ct_t).numpy()[0] * ys + ym)[0],
                                        clip_lb, clip_ub))
            allc = np.array(allc)
        else:  # random generation inside clip bounds (same total count)
            total = kept.shape[0] * n_each
            allc = rng.uniform(clip_lb, clip_ub, size=(total, n_cond))
        cnorm = (allc - ym) / ys

        if selection == "verifier":
            ep = verifier_predict(verifiers, torch.tensor(cnorm, dtype=torch.float32, device=device))
            eo = ((ep * xs + xm) * np.asarray(direction, float)) @ np.asarray(weights, float)
            P, U = eo.mean(0), eo.std(0)
            keep = np.argsort(-P)[:max(COMMON["batch_size"],
                                       int(np.ceil(cnorm.shape[0] * V2["verifier_keep_frac"])))]
            sl = greedy_select_v2(cnorm[keep], P[keep], U[keep], COMMON["batch_size"],
                                  V2["w_perf"], COMMON["alpha_uncertainty"])
            sel = keep[sl]
        else:  # random selection of B
            sel = rng.choice(cnorm.shape[0], min(COMMON["batch_size"], cnorm.shape[0]),
                             replace=False)

        for li in sel:
            cr = allc[li]
            pp = oracle.predict(cr.reshape(1, -1))[0]
            best = max(best, objective_value(pp, direction, weights))
            ds.x = torch.cat([ds.x, torch.tensor((pp - xm) / xs, dtype=torch.float)], 0)
            ds.y = torch.cat([ds.y, torch.tensor((cr - ym) / ys, dtype=torch.float)], 0)

        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        if need_diffu:
            for _ in range(50):
                pred.fit(loader, op, lf)
            for _ in range(50):
                diffu.fit(loader, odf)
        if need_verifier:
            train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 50)

        rows.append({"iteration": c + 1, "best_value": best,
                     "cycle_time_sec": time.perf_counter() - t0})
    return rows


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="methane_conv,power_plant")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--variants", default="no_diffusion,no_selection,no_perf_filter")
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/ablation_components")
    ap.add_argument("--full-dir", default="../results/v2_final/so")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    variants = [v for v in args.variants.split(",") if v]
    trials = args.trials
    os.makedirs(args.outdir, exist_ok=True)

    if not args.summary_only:
        problems = {ds: load_problem(DATASETS[ds]) for ds in datasets}
        for ds in datasets:
            comp, perf, oracle = problems[ds]
            for variant in variants:
                gm, pf, se = VARIANTS[variant]
                for seed in seeds:
                    tag = f"{variant}_{ds}_seed{seed}"
                    out_path = os.path.join(args.outdir, tag + ".csv")
                    if os.path.exists(out_path):
                        print(f"[skip] {tag}", flush=True)
                        continue
                    print(f"[run ] {tag} ...", flush=True)
                    rows = run_variant(DATASETS[ds], seed, comp, perf, oracle, trials, gm, pf, se)
                    df = pd.DataFrame(rows)
                    df.insert(0, "variant", variant)
                    df.insert(1, "dataset", ds)
                    df.insert(2, "seed", seed)
                    df = df[["variant", "dataset", "seed", "iteration", "best_value", "cycle_time_sec"]]
                    df.to_csv(out_path, index=False)
                    print(f"       final {rows[-1]['best_value']:.4f}, "
                          f"cyc {np.mean([r['cycle_time_sec'] for r in rows]):.2f}s", flush=True)

    build_summary(args.outdir, args.full_dir, datasets, seeds, trials)


def build_summary(outdir, full_dir, datasets, seeds, trials):
    summary = {"config": {**COMMON, "trials": trials, "seeds": seeds},
               "variant_definitions": {k: {"gen_mode": v[0], "perf_filter": v[1], "selection": v[2]}
                                       for k, v in VARIANTS.items()},
               "results": {}, "full_vs_variant_mannwhitney": {}}
    for ds in datasets:
        summary["results"][ds] = {}
        finals_by = {}
        for variant in VARIANTS:
            base = full_dir if variant == "full" else outdir
            pref = "DALIv2" if variant == "full" else variant
            finals, aucs, cyc = [], [], []
            for seed in seeds:
                p = os.path.join(base, f"{pref}_{ds}_seed{seed}.csv")
                if not os.path.exists(p):
                    continue
                df = pd.read_csv(p).sort_values("iteration")
                finals.append(float(df["best_value"].iloc[-1]))
                aucs.append(auc_of(df["best_value"].values))
                cyc.append(float(df["cycle_time_sec"].mean()))
            if not finals:
                continue
            n = len(finals)
            finals_by[variant] = finals
            summary["results"][ds][variant] = {
                "n_seeds": n,
                "final_best_mean": float(np.mean(finals)),
                "final_best_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else 0.0,
                "mean_cycle_time_sec": float(np.mean(cyc)),
            }
        full = finals_by.get("full")
        if full:
            summary["full_vs_variant_mannwhitney"][ds] = {}
            for variant, b in finals_by.items():
                if variant == "full" or not b:
                    continue
                try:
                    U, p = mannwhitneyu(full, b, alternative="two-sided")
                    summary["full_vs_variant_mannwhitney"][ds][variant] = {
                        "p_two_sided": float(p),
                        "full_mean": float(np.mean(full)),
                        f"{variant}_mean": float(np.mean(b)),
                        "full_minus_variant": float(np.mean(full) - np.mean(b)),
                    }
                except ValueError as e:
                    summary["full_vs_variant_mannwhitney"][ds][variant] = {"error": str(e)}
    out = os.path.join(outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
