"""Multi-objective (MOO) baselines for DALI resubmission: qNEHVI (BoTorch), NSGA-II (pymoo).

Problems (3 objectives each, extracted from the original pareto scripts):
  - steel_fatigue : perf dims [3, 4, 7]  -- all minimized
                    (objective_direction [0,0,0,-1,-1,0,0,-1])
  - methane_conv  : perf dims [2, 3, 4]  -- max, min, max
                    (objective_direction [0,0,1,-1,1])

Protocol: warm start 200 (same indices as SO runs), oracle evaluation budget of
100 new conditions per run.
  - qNEHVI : 20 cycles x q=5
  - NSGA-II: pop 10 (seeded from warm-start nondominated front), 10 generations x 10

Metrics per cycle (paper method, analyze_logs_pareto_sp.py):
  - min-space mapping (maximize dims * -1), Pareto front of PROPOSED points so far,
    hypervolume by 3D grid approximation (n=40), normalized to nHV with FIXED
    dataset-derived bounds (full xlsx perf range in min-space) and the paper's
    reference point rule (max + eps in min-space over the full dataset).
    Fixed bounds keep nHV comparable when DALI-MOO is added later.
  - |P| = Pareto front size.

Per-run CSV columns: method, dataset, seed, iteration, best_value, cycle_time_sec,
n_pareto, n_evals_cum   (best_value stores nHV).
Evaluated points are also dumped to <tag>_points.csv for paper-style re-analysis.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize as pymoo_minimize

from run_so_experiments import (
    DATASETS, COMMON, DEFAULT_SEEDS, load_problem, warm_start_indices,
)

DTYPE = torch.double

# Active objective dims (within the perf vector) and their directions (+1 max, -1 min)
MOO_PROBLEMS = {
    "steel_fatigue": {"obj_dims": [3, 4, 7], "obj_dirs": [-1, -1, -1]},
    "methane_conv": {"obj_dims": [2, 3, 4], "obj_dirs": [1, -1, 1]},
}

HV_GRID_N = 40
REF_EPS = 1e-6


# ---------------------------------------------------------------------------
# Paper-style Pareto / HV utilities (min-space)
# ---------------------------------------------------------------------------
def to_min_space(perf, obj_dims, obj_dirs):
    """Extract active objectives and map to minimization space."""
    P = np.asarray(perf, dtype=float)[:, obj_dims].copy()
    for j, d in enumerate(obj_dirs):
        if d > 0:
            P[:, j] *= -1.0
    return P


def pareto_front_idx(points_min):
    n = points_min.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_eff[i]:
            continue
        dom = np.all(points_min <= points_min[i], axis=1) & np.any(points_min < points_min[i], axis=1)
        dom[i] = False
        if np.any(dom):
            is_eff[i] = False
    return np.where(is_eff)[0]


def hypervolume_3d_grid(pareto_min, ref_min, n=HV_GRID_N):
    """Vectorized version of the paper's grid HV (identical grid construction)."""
    if pareto_min.shape[0] == 0:
        return 0.0
    mins = np.min(pareto_min, axis=0)
    xs = np.linspace(mins[0], ref_min[0], n)
    ys = np.linspace(mins[1], ref_min[1], n)
    zs = np.linspace(mins[2], ref_min[2], n)
    if n < 2:
        return 0.0
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0]) * (zs[1] - zs[0])
    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)  # (n^3, 3)
    # dominated by any pareto point  <=>  exists p: all(p <= g)
    dominated = np.zeros(grid.shape[0], dtype=bool)
    for p in pareto_min:
        dominated |= np.all(grid >= p, axis=1)
    return float(dominated.sum() * cell)


def make_metric_context(perf_all, obj_dims, obj_dirs):
    """Fixed normalization bounds + ref point from the FULL dataset (method-independent)."""
    X_min = to_min_space(perf_all, obj_dims, obj_dirs)
    mins = X_min.min(axis=0)
    maxs = X_min.max(axis=0)
    ref_min = X_min.max(axis=0) + REF_EPS  # paper rule on the full dataset
    denom = np.maximum(maxs - mins, 1e-12)
    ref_norm = (ref_min - mins) / denom
    return {"mins": mins, "denom": denom, "ref_norm": ref_norm}


def nhv_and_psize(perf_proposed, obj_dims, obj_dirs, ctx):
    """Normalized HV and Pareto size of proposed points (paper method)."""
    if len(perf_proposed) == 0:
        return 0.0, 0
    X_min = to_min_space(np.asarray(perf_proposed), obj_dims, obj_dirs)
    X_norm = (X_min - ctx["mins"]) / ctx["denom"]
    P_idx = pareto_front_idx(X_norm)
    P = X_norm[P_idx]
    # points beyond the ref point contribute nothing; clip for the grid
    P_eff = P[np.all(P <= ctx["ref_norm"], axis=1)]
    if P_eff.shape[0] == 0:
        return 0.0, len(P_idx)
    return hypervolume_3d_grid(P_eff, ctx["ref_norm"]), len(P_idx)


# ---------------------------------------------------------------------------
# Method: qNEHVI (BoTorch)
# ---------------------------------------------------------------------------
def run_qnehvi(ds_name, ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, trials, ctx):
    np.random.seed(seed)
    torch.manual_seed(seed)
    obj_dims, obj_dirs = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]

    lb = comp_all.min(axis=0)
    ub = comp_all.max(axis=0)
    dim = len(ds_cfg["cond_idx"])
    bounds = torch.stack([torch.zeros(dim, dtype=DTYPE), torch.ones(dim, dtype=DTYPE)])

    idx_init = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    X = torch.tensor((comp_all[idx_init] - lb) / (ub - lb), dtype=DTYPE)
    # botorch maximizes: obj_max = perf_active * dir
    Y_max = perf_all[idx_init][:, obj_dims] * np.asarray(obj_dirs, dtype=float)
    Y = torch.tensor(Y_max, dtype=DTYPE)

    # fixed ref point in max-space: slightly worse than warm-start nadir
    nadir = Y.min(dim=0).values
    rng_y = Y.max(dim=0).values - nadir
    ref_point = (nadir - 0.01 * rng_y).tolist()

    proposed_perf = []
    rows = []

    for t in range(trials):
        t0 = time.perf_counter()
        models = []
        for j in range(Y.shape[1]):
            m = SingleTaskGP(X, Y[:, j:j + 1], outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
            models.append(m)
        from botorch.models.model_list_gp_regression import ModelListGP
        model = ModelListGP(*models)

        # alpha=0.1: approximate box decomposition (3x speedup on CPU, standard practice)
        acqf = qLogNoisyExpectedHypervolumeImprovement(
            model=model, ref_point=ref_point, X_baseline=X, prune_baseline=True,
            alpha=0.1,
        )
        X_next, _ = optimize_acqf(
            acqf, bounds=bounds, q=COMMON["batch_size"],
            num_restarts=5, raw_samples=64, sequential=True,
        )
        X_next = X_next.detach()
        X_next_raw = X_next.numpy() * (ub - lb) + lb
        perf_preds = oracle.predict(X_next_raw)
        proposed_perf.extend(list(perf_preds))

        Y_next = torch.tensor(
            perf_preds[:, obj_dims] * np.asarray(obj_dirs, dtype=float), dtype=DTYPE)
        X = torch.cat([X, X_next], dim=0)
        Y = torch.cat([Y, Y_next], dim=0)

        nhv, psize = nhv_and_psize(proposed_perf, obj_dims, obj_dirs, ctx)
        cycle_time = time.perf_counter() - t0
        rows.append({"iteration": t + 1, "best_value": nhv, "cycle_time_sec": cycle_time,
                     "n_pareto": psize, "n_evals_cum": len(proposed_perf)})
        print(f"      [qNEHVI {ds_name} s{seed}] cycle {t+1}/{trials}: "
              f"{cycle_time:.1f}s, nHV {nhv:.4f}, |P| {psize}", flush=True)

    return rows, np.asarray(proposed_perf)


# ---------------------------------------------------------------------------
# Method: NSGA-II (pymoo, oracle-direct, budget-matched)
# ---------------------------------------------------------------------------
class OracleMOOProblem(Problem):
    def __init__(self, oracle, obj_dims, obj_dirs, lb, ub, recorder):
        super().__init__(n_var=len(lb), n_obj=len(obj_dims), xl=lb, xu=ub)
        self.oracle = oracle
        self.obj_dims = obj_dims
        self.obj_dirs = np.asarray(obj_dirs, dtype=float)
        self.recorder = recorder  # list collecting every oracle-evaluated perf

    def _evaluate(self, X, out, *args, **kwargs):
        perf = self.oracle.predict(X)
        self.recorder.extend(list(perf))
        F = perf[:, self.obj_dims] * (-self.obj_dirs)  # pymoo minimizes
        out["F"] = F


def run_nsga2(ds_name, ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, trials, ctx):
    np.random.seed(seed)
    obj_dims, obj_dirs = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]
    lb = comp_all.min(axis=0)
    ub = comp_all.max(axis=0)

    POP = 10
    N_GEN = 10  # 10 offspring x 10 gens = 100 new evals (budget-matched)

    idx_init = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    ws_comp = comp_all[idx_init]
    ws_perf = perf_all[idx_init]

    # initial population: warm-start nondominated front, filled with random warm-start points
    ws_min = to_min_space(ws_perf, obj_dims, obj_dirs)
    front = pareto_front_idx(ws_min)
    rng = np.random.RandomState(seed)
    if len(front) >= POP:
        init_idx = front[:POP]
    else:
        rest = np.setdiff1d(np.arange(len(ws_comp)), front)
        fill = rng.choice(rest, POP - len(front), replace=False)
        init_idx = np.concatenate([front, fill])
    init_X = ws_comp[init_idx]

    recorder = []
    problem = OracleMOOProblem(oracle, obj_dims, obj_dirs, lb, ub, recorder)
    algo = NSGA2(pop_size=POP, sampling=init_X, eliminate_duplicates=True)

    rows = []
    state = {"prev_evals": 0, "t_last": time.perf_counter(), "gen": 0}

    def callback(alg):
        # called after each generation's evaluation
        gen = alg.n_gen
        if gen is None or gen <= state["gen"]:
            return
        state["gen"] = gen
        now = time.perf_counter()
        cycle_time = now - state["t_last"]
        state["t_last"] = now
        # exclude the initial population re-evaluation (already-known warm-start points)
        new_evals = recorder[POP:]
        nhv, psize = nhv_and_psize(new_evals, obj_dims, obj_dirs, ctx)
        rows.append({"iteration": gen - 1 if gen > 1 else 0, "best_value": nhv,
                     "cycle_time_sec": cycle_time,
                     "n_pareto": psize, "n_evals_cum": len(new_evals)})

    pymoo_minimize(problem, algo, ("n_gen", N_GEN + 1), seed=int(seed),
                   verbose=False, callback=callback)

    # drop the generation-1 row (initial population evaluation, 0 new points)
    rows = [r for r in rows if r["iteration"] >= 1]
    for i, r in enumerate(rows):
        r["iteration"] = i + 1
    new_perf = np.asarray(recorder[POP:]) if len(recorder) > POP else np.empty((0, perf_all.shape[1]))
    return rows, new_perf


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="qNEHVI,NSGA2")
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/baselines")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    trials = args.trials
    os.makedirs(args.outdir, exist_ok=True)

    runners = {"qNEHVI": run_qnehvi, "NSGA2": run_nsga2}

    if not args.summary_only:
        for ds_name in datasets:
            print(f"[load] {ds_name} ...", flush=True)
            comp_all, perf_all, oracle = load_problem(DATASETS[ds_name])
            ctx = make_metric_context(perf_all, MOO_PROBLEMS[ds_name]["obj_dims"],
                                      MOO_PROBLEMS[ds_name]["obj_dirs"])
            for method in methods:
                for seed in seeds:
                    tag = f"{method}_{ds_name}_seed{seed}"
                    out_path = os.path.join(args.outdir, tag + ".csv")
                    if os.path.exists(out_path):
                        print(f"[skip] {tag} (exists)", flush=True)
                        continue
                    print(f"[run ] {tag} ...", flush=True)
                    run_t0 = time.perf_counter()
                    rows, proposed = runners[method](
                        ds_name, DATASETS[ds_name], MOO_PROBLEMS[ds_name], seed,
                        comp_all, perf_all, oracle, trials, ctx,
                    )
                    wall = time.perf_counter() - run_t0
                    df = pd.DataFrame(rows)
                    df.insert(0, "method", method)
                    df.insert(1, "dataset", ds_name)
                    df.insert(2, "seed", seed)
                    df.to_csv(out_path, index=False)
                    pd.DataFrame(
                        proposed, columns=[f"perf_{i}" for i in range(proposed.shape[1])]
                    ).to_csv(os.path.join(args.outdir, tag + "_points.csv"), index=False)
                    print(f"       done in {wall:.1f}s (final nHV "
                          f"{rows[-1]['best_value']:.4f}, |P| {rows[-1]['n_pareto']})",
                          flush=True)

    build_summary(args.outdir, methods, datasets, seeds)


def build_summary(outdir, methods, datasets, seeds):
    summary = {
        "metric": "normalized hypervolume (paper method: min-space, 3D grid n=40, "
                  "fixed dataset-derived bounds and ref point)",
        "moo_problems": {d: MOO_PROBLEMS[d] for d in datasets},
        "results": {},
    }
    for ds_name in datasets:
        summary["results"][ds_name] = {}
        for method in methods:
            finals, psizes, walls, evals = [], [], [], []
            for seed in seeds:
                path = os.path.join(outdir, f"{method}_{ds_name}_seed{seed}.csv")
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
            summary["results"][ds_name][method] = {
                "n_seeds": n,
                "oracle_evals_per_run": sorted(set(evals)),
                "oracle_eval_note": (
                    "NSGA2: initial population = 10 already-measured warm-start points "
                    "(re-used, not new experiments); counts are NEW oracle evaluations only."
                    if method == "NSGA2" else
                    "20 cycles x q=5 = 100 new oracle evaluations."),
                "final_nhv_mean": float(np.mean(finals)),
                "final_nhv_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "final_pareto_size_mean": float(np.mean(psizes)),
                "final_pareto_size_std": float(np.std(psizes, ddof=1)) if n > 1 else 0.0,
                "total_wall_clock_sec": float(np.sum(walls)),
                "final_nhv_per_seed": dict(zip(map(str, seeds[:n]), finals)),
            }

    out = os.path.join(outdir, "summary_moo.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
