"""DALI v2 multi-objective (prompt 7, experiment 2).

v1 MOO (run_dali_moo.py) + the two v2 modules adapted to the multi-objective setting:

  Module 1 - Verifier ensemble (forward cond -> perf, multi-output FCNN x5, DIFFERENT
             family from the XGBoost oracle, to avoid model-match bias):
    * non-domination score P[i] = (#known points that candidate i dominates)
                                  - (#known points that dominate candidate i)   in min-space,
      using the ensemble-MEAN predicted performance. Higher = more likely to push the
      Pareto front outward. A hard filter keeps the top 50% by P before selection.
    * uncertainty U[i] = mean over objectives of the ensemble STD (replaces v1 kNN k=2).
    * diversity D = greedy max-min in condition space (unchanged).
    final score = w_p*P + (1-w_p)*(alpha*U + (1-alpha)*D), greedy batch B.

  Module 2 - Adaptive target filter (replaces the fixed strict-Pareto target filter):
    epsilon-nondominated selection of performance targets. A target is kept unless some
    other target epsilon-dominates it (dominates by an absolute margin eps*range per dim).
    epsilon starts large (loose, exploratory -> keeps many near-front targets) and
    decreases linearly to 0 (strict Pareto, exploitative) by the last cycle.

Budget matched to qNEHVI / NSGA-II / DALI v1 MOO: 20 cycles x B=5 = 100 oracle evals.
Per-cycle nHV/|P| use the SAME fixed dataset-derived normalization as the baselines
(for convergence curves); a separate union-normalized final nHV is computed by
recompute_moo_union.py across all methods (prompt 7 requirement, prevents nHV>1).

Output: results/v2_final/moo/  (DALIv2_<ds>_seed<seed>.csv + _points.csv)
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
    DATASETS, COMMON, DEFAULT_SEEDS, load_problem, warm_start_indices,
    greedy_diverse_batch,
)
from run_moo_baselines import (
    MOO_PROBLEMS, make_metric_context, nhv_and_psize, to_min_space, pareto_front_idx,
)
from run_dali_v2 import train_verifier_ensemble, verifier_predict, greedy_select_v2, V2
from run_dali_moo import MOO_DALI

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPS_START = 0.10   # adaptive epsilon-nondominated target filter schedule
EPS_END = 0.0
MAX_TARGETS = 80   # cap kept targets (keeps diffusion cost ~ v1 strict-Pareto scale)


def adaptive_eps(trial, trials):
    if trials <= 1:
        return EPS_END
    return EPS_START + (EPS_END - EPS_START) * trial / (trials - 1)


def eps_nondominated_idx(objs_min, eps_frac):
    """Indices kept under epsilon-dominance in minimization space.
    eps_frac=0 -> strict Pareto front. Larger eps -> looser (keeps more)."""
    n = objs_min.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    rng = objs_min.max(axis=0) - objs_min.min(axis=0)
    eps = eps_frac * np.maximum(rng, 1e-12)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        # i removed if some j epsilon-dominates it: objs[j] <= objs[i]-eps (all), strict any
        dominated = np.all(objs_min <= objs_min[i] - eps, axis=1) & \
                    np.any(objs_min < objs_min[i] - eps, axis=1)
        dominated[i] = False
        if np.any(dominated):
            keep[i] = False
    return np.where(keep)[0]


def net_domination_score(cand_min, known_min):
    """P[i] = (#known dominated by cand_i) - (#known dominating cand_i), in min-space."""
    P = np.zeros(cand_min.shape[0], dtype=float)
    for i in range(cand_min.shape[0]):
        c = cand_min[i]
        dominates = np.sum(np.all(known_min >= c, axis=1) & np.any(known_min > c, axis=1))
        dominated_by = np.sum(np.all(known_min <= c, axis=1) & np.any(known_min < c, axis=1))
        P[i] = dominates - dominated_by
    return P


def run_dali_moo_v2(ds_name, ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, trials, ctx,
                    do_clip=True):
    np.random.seed(seed)
    torch.manual_seed(seed)
    obj_dims, obj_dirs = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]
    n_perf = len(ds_cfg["perf_idx"])
    n_cond = len(ds_cfg["cond_idx"])

    clip_lb = comp_all.min(axis=0)
    clip_ub = comp_all.max(axis=0)

    idx_train = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    perf_train = perf_all[idx_train]
    comp_train = comp_all[idx_train]

    x_mean = perf_train.mean(axis=0, keepdims=True)
    x_std = perf_train.std(axis=0, keepdims=True) + 1e-8
    y_mean = comp_train.mean(axis=0, keepdims=True)
    y_std = comp_train.std(axis=0, keepdims=True) + 1e-8

    dataset_train = Dataset(
        torch.tensor((perf_train - x_mean) / x_std, dtype=torch.float),
        torch.tensor((comp_train - y_mean) / y_std, dtype=torch.float),
        x_mean, x_std, y_mean, y_std,
    )
    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
    var_stat = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}

    pred_model = FCNN(n_perf, n_cond, dataset_train).to(device)
    opt_pred = torch.optim.AdamW(pred_model.parameters(), lr=5e-4, weight_decay=1e-6)
    loss_func = torch.nn.MSELoss()
    for _ in range(200):
        pred_model.fit(loader_train, opt_pred, loss_func)

    diffu_model = CondDiffu(n_perf, n_cond, num_steps=200,
                            pred_model=pred_model, var_stat=var_stat).to(device)
    opt_diffu = torch.optim.AdamW(diffu_model.parameters(), lr=5e-4, weight_decay=5e-6)
    for _ in range(200):
        diffu_model.fit(loader_train, opt_diffu)

    # verifier ensemble (cond -> perf), different family from oracle
    verifiers = []
    for i in range(V2["n_verifiers"]):
        torch.manual_seed(seed * 100 + i)
        m = FCNN(n_cond, n_perf, dataset_train).to(device)
        verifiers.append((m, torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-6)))
    torch.manual_seed(seed)
    train_verifier_ensemble(verifiers, dataset_train.y.to(device), dataset_train.x.to(device), 200)

    proposed_perf = []
    rows = []

    for trial in range(trials):
        t0 = time.perf_counter()

        perf_train_raw = dataset_train.x.numpy() * x_std + x_mean
        lb = perf_train_raw.min(axis=0)
        ub = perf_train_raw.max(axis=0)
        targets_raw = np.random.uniform(lb, ub, size=(MOO_DALI["num_target_candidates"], n_perf))

        # Module 2: adaptive epsilon-nondominated target filter
        eps = adaptive_eps(trial, trials)
        objs = to_min_space(targets_raw, obj_dims, obj_dirs)
        keep = eps_nondominated_idx(objs, eps)
        targets_raw = targets_raw[keep]
        if targets_raw.shape[0] == 0:
            targets_raw = np.random.uniform(lb, ub, size=(10, n_perf))
        if targets_raw.shape[0] > MAX_TARGETS:  # cap diffusion cost
            sub = np.random.choice(targets_raw.shape[0], MAX_TARGETS, replace=False)
            targets_raw = targets_raw[sub]

        # diffusion generation
        all_comps = []
        for cand_x in targets_raw:
            cand_norm = (cand_x - x_mean) / x_std
            cand_tensor = torch.tensor(cand_norm, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                comp_norm = diffu_model.predict(cand_tensor).numpy()[0]
                comp_raw = (comp_norm * y_std + y_mean)[0]
                if do_clip:
                    comp_raw = np.clip(comp_raw, clip_lb, clip_ub)
                all_comps.append(comp_raw)
        all_comps = np.array(all_comps)
        comps_norm = (all_comps - y_mean) / y_std

        # Module 1: verifier ensemble -> predicted perf, min-space
        cand_cond_tensor = torch.tensor(comps_norm, dtype=torch.float32, device=device)
        ens_pred_norm = verifier_predict(verifiers, cand_cond_tensor)        # (E,N,perf_dim)
        ens_pred_raw = ens_pred_norm * x_std + x_mean                        # (E,N,perf_dim)
        ens_mean_raw = ens_pred_raw.mean(axis=0)                             # (N,perf_dim)
        cand_min = to_min_space(ens_mean_raw, obj_dims, obj_dirs)            # (N,k)
        # ensemble std on the active objectives -> uncertainty
        ens_obj_each = np.stack([to_min_space(ens_pred_raw[e], obj_dims, obj_dirs)
                                 for e in range(ens_pred_raw.shape[0])], axis=0)  # (E,N,k)
        U_score = ens_obj_each.std(axis=0).mean(axis=1)                       # (N,)

        # non-domination score vs currently known points (warm start + proposed)
        known_perf = np.vstack([perf_train] + ([np.asarray(proposed_perf)] if proposed_perf else []))
        known_min = to_min_space(known_perf, obj_dims, obj_dirs)
        P_score = net_domination_score(cand_min, known_min)

        # hard filter top 50% by P, then greedy P+U+D
        N = comps_norm.shape[0]
        keep_n = max(COMMON["batch_size"], int(np.ceil(N * V2["verifier_keep_frac"])))
        keep_idx = np.argsort(-P_score)[:keep_n]
        sel_local = greedy_select_v2(comps_norm[keep_idx], P_score[keep_idx], U_score[keep_idx],
                                     COMMON["batch_size"], V2["w_perf"], COMMON["alpha_uncertainty"])
        sel_idx = keep_idx[sel_local]

        # oracle evaluates selected batch
        for idx_local in sel_idx:
            comp_raw = all_comps[idx_local]
            pred_perf = oracle.predict(comp_raw.reshape(1, -1))[0]
            proposed_perf.append(pred_perf)
            perf_norm = (pred_perf - x_mean) / x_std
            comp_norm = (comp_raw - y_mean) / y_std
            dataset_train.x = torch.cat([dataset_train.x, torch.tensor(perf_norm, dtype=torch.float)], dim=0)
            dataset_train.y = torch.cat([dataset_train.y, torch.tensor(comp_norm, dtype=torch.float)], dim=0)

        # retrain all
        loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
        for _ in range(50):
            pred_model.fit(loader_train, opt_pred, loss_func)
        for _ in range(50):
            diffu_model.fit(loader_train, opt_diffu)
        train_verifier_ensemble(verifiers, dataset_train.y.to(device), dataset_train.x.to(device), 50)

        nhv, psize = nhv_and_psize(proposed_perf, obj_dims, obj_dirs, ctx)
        cycle_time = time.perf_counter() - t0
        rows.append({"iteration": trial + 1, "best_value": nhv, "cycle_time_sec": cycle_time,
                     "n_pareto": psize, "n_evals_cum": len(proposed_perf)})
        print(f"      [DALIv2-MOO {ds_name} s{seed}] cyc {trial+1}/{trials}: "
              f"{cycle_time:.1f}s eps={eps:.3f} nHV {nhv:.4f} |P| {psize}", flush=True)

    return rows, np.asarray(proposed_perf)


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/v2_final/moo")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    trials = args.trials
    os.makedirs(args.outdir, exist_ok=True)

    if not args.summary_only:
        for ds_name in datasets:
            print(f"[load] {ds_name} ...", flush=True)
            comp_all, perf_all, oracle = load_problem(DATASETS[ds_name])
            ctx = make_metric_context(perf_all, MOO_PROBLEMS[ds_name]["obj_dims"],
                                      MOO_PROBLEMS[ds_name]["obj_dirs"])
            for seed in seeds:
                tag = f"DALIv2_{ds_name}_seed{seed}"
                out_path = os.path.join(args.outdir, tag + ".csv")
                if os.path.exists(out_path):
                    print(f"[skip] {tag} (exists)", flush=True)
                    continue
                print(f"[run ] {tag} ...", flush=True)
                run_t0 = time.perf_counter()
                rows, proposed = run_dali_moo_v2(
                    ds_name, DATASETS[ds_name], MOO_PROBLEMS[ds_name], seed,
                    comp_all, perf_all, oracle, trials, ctx)
                wall = time.perf_counter() - run_t0
                df = pd.DataFrame(rows)
                df.insert(0, "method", "DALIv2")
                df.insert(1, "dataset", ds_name)
                df.insert(2, "seed", seed)
                df.to_csv(out_path, index=False)
                pd.DataFrame(proposed, columns=[f"perf_{i}" for i in range(proposed.shape[1])]
                             ).to_csv(os.path.join(args.outdir, tag + "_points.csv"), index=False)
                print(f"       done in {wall:.1f}s (final nHV {rows[-1]['best_value']:.4f}, "
                      f"|P| {rows[-1]['n_pareto']})", flush=True)

    # per-cycle (fixed-bounds) summary; union-normalized final nHV via recompute_moo_union.py
    summary = {"note": "per-cycle nHV uses fixed dataset bounds; union-normalized final "
                       "nHV in moo_union_summary.json", "results": {}}
    for ds_name in datasets:
        finals, psizes, walls, evals = [], [], [], []
        for seed in seeds:
            p = os.path.join(args.outdir, f"DALIv2_{ds_name}_seed{seed}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p).sort_values("iteration")
            finals.append(float(df["best_value"].iloc[-1]))
            psizes.append(int(df["n_pareto"].iloc[-1]))
            walls.append(float(df["cycle_time_sec"].sum()))
            evals.append(int(df["n_evals_cum"].iloc[-1]))
        if not finals:
            continue
        n = len(finals)
        summary["results"][ds_name] = {"DALIv2": {
            "n_seeds": n,
            "final_nhv_fixed_mean": float(np.mean(finals)),
            "final_nhv_fixed_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
            "final_pareto_size_mean": float(np.mean(psizes)),
            "total_wall_clock_sec": float(np.sum(walls)),
            "oracle_evals_per_run": sorted(set(evals)),
        }}
    out = os.path.join(args.outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
