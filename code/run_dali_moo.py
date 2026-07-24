"""DALI multi-objective (pareto mode) runs for comparison against qNEHVI / NSGA-II.

Faithful refactor of exec_active_learning_pareto_mod_sp.py:
  - target sampling from current performance range, N_cand=1000
  - Pareto-front filter on targets (active objectives only, min-space)
  - diffusion generates M=8 conditions per kept target, clipped to global bounds
  - kNN uncertainty (k=2, as in the pareto script) + greedy diverse batch B=5
  - oracle evaluates only the selected batch; 20 cycles -> 100 evals
    (same budget as qNEHVI / NSGA-II)

Metrics per cycle: nHV / |P| with the same fixed dataset-derived normalization
as run_moo_baselines.py. Output dir: results/moo_runs (same CSV format).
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
    comp_uncertainty_knn, greedy_diverse_batch,
)
from run_moo_baselines import (
    MOO_PROBLEMS, make_metric_context, nhv_and_psize, to_min_space,
    pareto_front_idx,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# pareto-script-specific settings (exec_active_learning_pareto_mod_sp.py)
MOO_DALI = {
    "num_target_candidates": 1000,
    "knn_k": 2,
}


def run_dali_moo(ds_name, ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, trials, ctx):
    np.random.seed(seed)
    torch.manual_seed(seed)
    obj_dims, obj_dirs = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]
    n_perf = len(ds_cfg["perf_idx"])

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

    pred_model = FCNN(dataset_train.x.shape[1], dataset_train.y.shape[1], dataset_train).to(device)
    opt_pred = torch.optim.AdamW(pred_model.parameters(), lr=5e-4, weight_decay=1e-6)
    loss_func = torch.nn.MSELoss()
    for _ in range(200):
        pred_model.fit(loader_train, opt_pred, loss_func)

    diffu_model = CondDiffu(
        dataset_train.x.shape[1], dataset_train.y.shape[1],
        num_steps=200, pred_model=pred_model, var_stat=var_stat,
    ).to(device)
    opt_diffu = torch.optim.AdamW(diffu_model.parameters(), lr=5e-4, weight_decay=5e-6)
    for _ in range(200):
        diffu_model.fit(loader_train, opt_diffu)

    proposed_perf = []
    rows = []

    for trial in range(trials):
        t0 = time.perf_counter()

        # 1) sample performance targets from current range
        perf_train_raw = dataset_train.x.numpy() * x_std + x_mean
        lb = perf_train_raw.min(axis=0)
        ub = perf_train_raw.max(axis=0)
        targets_raw = np.random.uniform(
            lb, ub, size=(MOO_DALI["num_target_candidates"], n_perf))

        # 2) Pareto filter on targets (active objectives, min-space)
        objs = to_min_space(targets_raw, obj_dims, obj_dirs)
        keep = pareto_front_idx(objs)
        targets_raw = targets_raw[keep]
        if targets_raw.shape[0] == 0:  # fallback as in the original script
            targets_raw = np.random.uniform(lb, ub, size=(10, n_perf))

        # 3) diffusion samples per kept target
        all_comps = []
        for cand_x in targets_raw:
            cand_norm = (cand_x - x_mean) / x_std
            cand_tensor = torch.tensor(cand_norm, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                comp_norm = diffu_model.predict(cand_tensor).numpy()[0]
                comp_raw = (comp_norm * y_std + y_mean)[0]
                comp_raw = np.clip(comp_raw, clip_lb, clip_ub)
                all_comps.append(comp_raw)
        all_comps = np.array(all_comps)

        # 4) kNN uncertainty (k=2) + greedy diverse batch in condition space
        train_comps_raw = (dataset_train.y.numpy() * y_std + y_mean).reshape(-1, comp_all.shape[1])
        train_comps_norm = (train_comps_raw - y_mean) / y_std
        comps_norm = (all_comps - y_mean) / y_std
        U = comp_uncertainty_knn(comps_norm, train_comps_norm, k=MOO_DALI["knn_k"])
        sel_idx = greedy_diverse_batch(
            comps_norm, U, COMMON["batch_size"], COMMON["alpha_uncertainty"])

        # 5) oracle evaluates selected batch only
        for idx_local in sel_idx:
            comp_raw = all_comps[idx_local]
            pred_perf = oracle.predict(comp_raw.reshape(1, -1))[0]
            proposed_perf.append(pred_perf)
            perf_norm = (pred_perf - x_mean) / x_std
            comp_norm = (comp_raw - y_mean) / y_std
            dataset_train.x = torch.cat(
                [dataset_train.x, torch.tensor(perf_norm, dtype=torch.float)], dim=0)
            dataset_train.y = torch.cat(
                [dataset_train.y, torch.tensor(comp_norm, dtype=torch.float)], dim=0)

        # 6) retrain
        loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
        for _ in range(50):
            pred_model.fit(loader_train, opt_pred, loss_func)
        for _ in range(50):
            diffu_model.fit(loader_train, opt_diffu)

        nhv, psize = nhv_and_psize(proposed_perf, obj_dims, obj_dirs, ctx)
        cycle_time = time.perf_counter() - t0
        rows.append({"iteration": trial + 1, "best_value": nhv,
                     "cycle_time_sec": cycle_time,
                     "n_pareto": psize, "n_evals_cum": len(proposed_perf)})
        print(f"      [DALI-MOO {ds_name} s{seed}] cycle {trial+1}/{trials}: "
              f"{cycle_time:.1f}s, nHV {nhv:.4f}, |P| {psize}", flush=True)

    return rows, np.asarray(proposed_perf)


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/moo_runs")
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
                tag = f"DALI_{ds_name}_seed{seed}"
                out_path = os.path.join(args.outdir, tag + ".csv")
                if os.path.exists(out_path):
                    print(f"[skip] {tag} (exists)", flush=True)
                    continue
                print(f"[run ] {tag} ...", flush=True)
                run_t0 = time.perf_counter()
                rows, proposed = run_dali_moo(
                    ds_name, DATASETS[ds_name], MOO_PROBLEMS[ds_name], seed,
                    comp_all, perf_all, oracle, trials, ctx,
                )
                wall = time.perf_counter() - run_t0
                df = pd.DataFrame(rows)
                df.insert(0, "method", "DALI")
                df.insert(1, "dataset", ds_name)
                df.insert(2, "seed", seed)
                df.to_csv(out_path, index=False)
                pd.DataFrame(
                    proposed, columns=[f"perf_{i}" for i in range(proposed.shape[1])]
                ).to_csv(os.path.join(args.outdir, tag + "_points.csv"), index=False)
                print(f"       done in {wall:.1f}s (final nHV {rows[-1]['best_value']:.4f}, "
                      f"|P| {rows[-1]['n_pareto']})", flush=True)

    build_summary(args.outdir, datasets, seeds)


def build_summary(outdir, datasets, seeds):
    summary = {
        "metric": "normalized hypervolume (same fixed normalization as baselines)",
        "config": {**MOO_DALI, "batch_size": COMMON["batch_size"],
                   "initial_train_size": COMMON["initial_train_size"],
                   "oracle_eval_budget_per_run": COMMON["trials"] * COMMON["batch_size"]},
        "results": {},
    }
    for ds_name in datasets:
        finals, psizes, walls, evals = [], [], [], []
        for seed in seeds:
            path = os.path.join(outdir, f"DALI_{ds_name}_seed{seed}.csv")
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path).sort_values("iteration")
            finals.append(float(df["best_value"].iloc[-1]))
            psizes.append(int(df["n_pareto"].iloc[-1]))
            walls.append(float(df["cycle_time_sec"].sum()))
            evals.append(int(df["n_evals_cum"].iloc[-1]))
        if not finals:
            continue
        n = len(finals)
        summary["results"][ds_name] = {
            "DALI": {
                "n_seeds": n,
                "final_nhv_mean": float(np.mean(finals)),
                "final_nhv_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "final_pareto_size_mean": float(np.mean(psizes)),
                "final_pareto_size_std": float(np.std(psizes, ddof=1)) if n > 1 else 0.0,
                "total_wall_clock_sec": float(np.sum(walls)),
                "oracle_evals_per_run": sorted(set(evals)),
                "final_nhv_per_seed": dict(zip(map(str, seeds[:n]), finals)),
            }
        }
    out = os.path.join(outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
