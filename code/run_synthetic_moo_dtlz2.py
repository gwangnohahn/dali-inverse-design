"""Track D -- MOO sanity benchmark on DTLZ2 (M=3, D=6) for the DALI revision.

Purpose: one point of contact with the standard suites used by recent
diffusion-MOO work (Chen 2026 uses DTLZ/WFG), requested implicitly by R3-1.
Small scope by design: 1 problem x 3 methods x 10 seeds.

Methods: DALIv2-MOO (verifier + adaptive epsilon-front filter), qNEHVI, NSGA-II.
Protocol: LHS warm start 200 on [0,1]^6, 20 cycles x q=5 = 100 oracle evals
(NSGA-II budget-matched: pop 10 x 10 generations). Oracle = analytic DTLZ2.

Metrics identical to the emulator MOO experiments (run_moo_baselines):
per-cycle normalized hypervolume (3d grid, fixed normalization context) and
Pareto-front size |P|; every evaluated objective vector dumped to _points.csv.
The normalization context is built from a fixed 100k uniform MC sample of the
objective space (seed 0) -- the analogue of "full dataset bounds", identical
for every method.

Output: results/synthetic_benchmark/track_D/
Usage:  python run_synthetic_moo_dtlz2.py                  # everything
        python run_synthetic_moo_dtlz2.py --methods qNEHVI --seeds 43 --trials 2
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.utils.data
from scipy.stats import mannwhitneyu, qmc

from ml.model import FCNN, CondDiffu
from util.data import Dataset

from run_so_experiments import COMMON, DEFAULT_SEEDS
from run_moo_baselines import (
    make_metric_context, nhv_and_psize, to_min_space, pareto_front_idx,
)
from run_dali_v2 import V2, train_verifier_ensemble, verifier_predict, greedy_select_v2
from run_dali_moo_v2 import adaptive_eps, eps_nondominated_idx, net_domination_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.double

DIM = 6            # decision variables
M = 3              # objectives (k = DIM - M + 1 = 4 distance variables)
NUM_TARGETS = 200  # target candidates per cycle (matches MOO_DALI setting)
MAX_TARGETS = 80
OBJ_DIMS = [0, 1, 2]
OBJ_DIRS = [-1, -1, -1]  # all minimized
MOO_CFG = {"obj_dims": OBJ_DIMS, "obj_dirs": OBJ_DIRS}


def dtlz2(X):
    """DTLZ2, M=3: returns (n, 3) objective matrix (minimize)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    g = ((X[:, M - 1:] - 0.5) ** 2).sum(axis=1)
    c1, s1 = np.cos(X[:, 0] * np.pi / 2), np.sin(X[:, 0] * np.pi / 2)
    c2, s2 = np.cos(X[:, 1] * np.pi / 2), np.sin(X[:, 1] * np.pi / 2)
    f1 = (1 + g) * c1 * c2
    f2 = (1 + g) * c1 * s2
    f3 = (1 + g) * s1
    return np.stack([f1, f2, f3], axis=1)


class AnalyticOracle:
    def predict(self, X):
        return dtlz2(X)


LB = np.zeros(DIM)
UB = np.ones(DIM)


def warm_start(seed, n=200):
    u = qmc.LatinHypercube(d=DIM, seed=seed).random(n)
    X0 = LB + u * (UB - LB)
    return X0, dtlz2(X0)


def build_ctx():
    rng = np.random.RandomState(0)
    perf_mc = dtlz2(rng.rand(100_000, DIM))
    return make_metric_context(perf_mc, OBJ_DIMS, OBJ_DIRS)


# ---------------------------------------------------------------------------
# DALIv2-MOO (adapted from run_dali_moo_v2 with box bounds / LHS warm start)
# ---------------------------------------------------------------------------
def run_dali_moo_v2_syn(seed, trials, ctx, oracle):
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_perf, n_cond = M, DIM
    clip_lb, clip_ub = LB, UB

    comp_train, perf_train = warm_start(seed)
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

    verifiers = []
    for i in range(V2["n_verifiers"]):
        torch.manual_seed(seed * 100 + i)
        m = FCNN(n_cond, n_perf, dataset_train).to(device)
        verifiers.append((m, torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-6)))
    torch.manual_seed(seed)
    train_verifier_ensemble(verifiers, dataset_train.y.to(device),
                            dataset_train.x.to(device), 200)

    proposed_perf = []
    rows = []
    for trial in range(trials):
        t0 = time.perf_counter()

        perf_raw = dataset_train.x.numpy() * x_std + x_mean
        lb_f, ub_f = perf_raw.min(axis=0), perf_raw.max(axis=0)
        targets_raw = np.random.uniform(lb_f, ub_f, size=(NUM_TARGETS, n_perf))
        eps = adaptive_eps(trial, trials)
        keep = eps_nondominated_idx(to_min_space(targets_raw, OBJ_DIMS, OBJ_DIRS), eps)
        targets_raw = targets_raw[keep]
        if targets_raw.shape[0] == 0:
            targets_raw = np.random.uniform(lb_f, ub_f, size=(10, n_perf))
        if targets_raw.shape[0] > MAX_TARGETS:
            sub = np.random.choice(targets_raw.shape[0], MAX_TARGETS, replace=False)
            targets_raw = targets_raw[sub]

        all_comps = []
        for cand_x in targets_raw:
            cand_norm = (cand_x - x_mean) / x_std
            cand_tensor = torch.tensor(cand_norm, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                comp_norm = diffu_model.predict(cand_tensor).numpy()[0]
                comp_raw = (comp_norm * y_std + y_mean)[0]
                all_comps.append(np.clip(comp_raw, clip_lb, clip_ub))
        all_comps = np.array(all_comps)
        comps_norm = (all_comps - y_mean) / y_std

        cand_tensor = torch.tensor(comps_norm, dtype=torch.float32, device=device)
        ens_pred_norm = verifier_predict(verifiers, cand_tensor)
        ens_pred_raw = ens_pred_norm * x_std + x_mean
        cand_min = to_min_space(ens_pred_raw.mean(axis=0), OBJ_DIMS, OBJ_DIRS)
        ens_obj_each = np.stack([to_min_space(ens_pred_raw[e], OBJ_DIMS, OBJ_DIRS)
                                 for e in range(ens_pred_raw.shape[0])], axis=0)
        U_score = ens_obj_each.std(axis=0).mean(axis=1)

        known_perf = np.vstack([perf_train] +
                               ([np.asarray(proposed_perf)] if proposed_perf else []))
        P_score = net_domination_score(cand_min,
                                       to_min_space(known_perf, OBJ_DIMS, OBJ_DIRS))

        N = comps_norm.shape[0]
        keep_n = max(COMMON["batch_size"], int(np.ceil(N * V2["verifier_keep_frac"])))
        keep_idx = np.argsort(-P_score)[:keep_n]
        sel_local = greedy_select_v2(comps_norm[keep_idx], P_score[keep_idx],
                                     U_score[keep_idx], COMMON["batch_size"],
                                     V2["w_perf"], COMMON["alpha_uncertainty"])
        sel_idx = keep_idx[sel_local]

        for idx_local in sel_idx:
            comp_raw = all_comps[idx_local]
            pred_perf = oracle.predict(comp_raw.reshape(1, -1))[0]
            proposed_perf.append(pred_perf)
            perf_norm = (pred_perf - x_mean) / x_std
            comp_norm = (comp_raw.reshape(1, -1) - y_mean) / y_std
            dataset_train.x = torch.cat(
                [dataset_train.x, torch.tensor(perf_norm.reshape(1, -1), dtype=torch.float)], dim=0)
            dataset_train.y = torch.cat(
                [dataset_train.y, torch.tensor(comp_norm, dtype=torch.float)], dim=0)

        loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
        for _ in range(50):
            pred_model.fit(loader_train, opt_pred, loss_func)
        for _ in range(50):
            diffu_model.fit(loader_train, opt_diffu)
        train_verifier_ensemble(verifiers, dataset_train.y.to(device),
                                dataset_train.x.to(device), 50)

        nhv, psize = nhv_and_psize(proposed_perf, OBJ_DIMS, OBJ_DIRS, ctx)
        rows.append({"iteration": trial + 1, "best_value": nhv,
                     "cycle_time_sec": time.perf_counter() - t0,
                     "n_pareto": psize, "n_evals_cum": len(proposed_perf)})
        print(f"      [DALIv2-MOO dtlz2 s{seed}] cyc {trial+1}/{trials}: "
              f"nHV {nhv:.4f} |P| {psize}", flush=True)
    return rows, np.asarray(proposed_perf)


# ---------------------------------------------------------------------------
# qNEHVI and NSGA-II (adapted with box bounds / LHS warm start)
# ---------------------------------------------------------------------------
def run_qnehvi_syn(seed, trials, ctx, oracle):
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from botorch.acquisition.multi_objective.logei import (
        qLogNoisyExpectedHypervolumeImprovement,
    )
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    np.random.seed(seed)
    torch.manual_seed(seed)
    X0, F0 = warm_start(seed)
    bounds = torch.stack([torch.zeros(DIM, dtype=DTYPE), torch.ones(DIM, dtype=DTYPE)])
    X = torch.tensor(X0, dtype=DTYPE)               # box is already [0,1]^D
    Y = torch.tensor(-F0, dtype=DTYPE)              # botorch maximizes
    nadir = Y.min(dim=0).values
    ref_point = (nadir - 0.01 * (Y.max(dim=0).values - nadir)).tolist()

    proposed_perf, rows = [], []
    for t in range(trials):
        t0 = time.perf_counter()
        models = []
        for j in range(Y.shape[1]):
            m = SingleTaskGP(X, Y[:, j:j + 1], outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
            models.append(m)
        acqf = qLogNoisyExpectedHypervolumeImprovement(
            model=ModelListGP(*models), ref_point=ref_point, X_baseline=X,
            prune_baseline=True, alpha=0.1)
        X_next, _ = optimize_acqf(acqf, bounds=bounds, q=COMMON["batch_size"],
                                  num_restarts=5, raw_samples=64, sequential=True)
        X_next = X_next.detach()
        F_next = oracle.predict(X_next.numpy())
        proposed_perf.extend(list(F_next))
        X = torch.cat([X, X_next], dim=0)
        Y = torch.cat([Y, torch.tensor(-F_next, dtype=DTYPE)], dim=0)
        nhv, psize = nhv_and_psize(proposed_perf, OBJ_DIMS, OBJ_DIRS, ctx)
        rows.append({"iteration": t + 1, "best_value": nhv,
                     "cycle_time_sec": time.perf_counter() - t0,
                     "n_pareto": psize, "n_evals_cum": len(proposed_perf)})
        print(f"      [qNEHVI dtlz2 s{seed}] cyc {t+1}/{trials}: nHV {nhv:.4f}",
              flush=True)
    return rows, np.asarray(proposed_perf)


def run_nsga2_syn(seed, trials, ctx, oracle):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem as PymooProblem
    from pymoo.optimize import minimize as pymoo_minimize

    np.random.seed(seed)
    X0, F0 = warm_start(seed)
    POP, N_GEN = 10, 10  # 10 x 10 = 100 new evals, budget-matched

    front = pareto_front_idx(to_min_space(F0, OBJ_DIMS, OBJ_DIRS))
    rng = np.random.RandomState(seed)
    if len(front) >= POP:
        init_idx = front[:POP]
    else:
        rest = np.setdiff1d(np.arange(len(X0)), front)
        init_idx = np.concatenate([front, rng.choice(rest, POP - len(front),
                                                     replace=False)])
    recorder = []

    class _P(PymooProblem):
        def __init__(self):
            super().__init__(n_var=DIM, n_obj=M, xl=LB, xu=UB)

        def _evaluate(self, X, out, *args, **kwargs):
            F = oracle.predict(X)
            recorder.extend(list(F))
            out["F"] = F  # already minimize

    rows = []
    state = {"t_last": time.perf_counter(), "gen": 0}

    def callback(alg):
        gen = alg.n_gen
        if gen is None or gen <= state["gen"]:
            return
        state["gen"] = gen
        now = time.perf_counter()
        ct = now - state["t_last"]
        state["t_last"] = now
        new_evals = recorder[POP:]
        nhv, psize = nhv_and_psize(new_evals, OBJ_DIMS, OBJ_DIRS, ctx)
        rows.append({"iteration": gen - 1 if gen > 1 else 0, "best_value": nhv,
                     "cycle_time_sec": ct, "n_pareto": psize,
                     "n_evals_cum": len(new_evals)})

    pymoo_minimize(_P(), NSGA2(pop_size=POP, sampling=X0[init_idx],
                               eliminate_duplicates=True),
                   ("n_gen", N_GEN + 1), seed=int(seed), verbose=False,
                   callback=callback)
    rows = [r for r in rows if r["iteration"] >= 1]
    for i, r in enumerate(rows):
        r["iteration"] = i + 1
    new_perf = np.asarray(recorder[POP:]) if len(recorder) > POP else np.empty((0, M))
    return rows, new_perf


METHODS = {"DALIv2MOO": run_dali_moo_v2_syn, "qNEHVI": run_qnehvi_syn,
           "NSGA2": run_nsga2_syn}


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="DALIv2MOO,qNEHVI,NSGA2")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/synthetic_benchmark/track_D")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    os.makedirs(args.outdir, exist_ok=True)
    ctx = build_ctx()
    oracle = AnalyticOracle()

    if not args.summary_only:
        for method in methods:
            for seed in seeds:
                tag = f"{method}_dtlz2_seed{seed}"
                out_path = os.path.join(args.outdir, tag + ".csv")
                if os.path.exists(out_path):
                    print(f"[skip] {tag} (exists)", flush=True)
                    continue
                print(f"[run ] {tag} ...", flush=True)
                run_t0 = time.perf_counter()
                rows, proposed = METHODS[method](seed, args.trials, ctx, oracle)
                df = pd.DataFrame(rows)
                df.insert(0, "method", method)
                df.insert(1, "problem", "dtlz2_m3d6")
                df.insert(2, "seed", seed)
                df.to_csv(out_path, index=False)
                pd.DataFrame(proposed, columns=[f"f{i}" for i in range(M)]).to_csv(
                    os.path.join(args.outdir, tag + "_points.csv"), index=False)
                print(f"       done in {time.perf_counter()-run_t0:.1f}s "
                      f"(final nHV {rows[-1]['best_value']:.4f})", flush=True)

    # summary
    summary = {"config": {"problem": f"DTLZ2 M={M} D={DIM}", "trials": args.trials,
                          "seeds": seeds}, "results": {}, "mannwhitney": {}}
    finals = {}
    for method in methods:
        fs, ps = [], []
        for seed in seeds:
            p = os.path.join(args.outdir, f"{method}_dtlz2_seed{seed}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p).sort_values("iteration")
            fs.append(float(df["best_value"].iloc[-1]))
            ps.append(int(df["n_pareto"].iloc[-1]))
        if not fs:
            continue
        finals[method] = fs
        summary["results"][method] = {
            "n_seeds": len(fs),
            "final_nhv_mean": float(np.mean(fs)),
            "final_nhv_std": float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0,
            "final_pareto_size_mean": float(np.mean(ps)),
        }
    a = finals.get("DALIv2MOO")
    if a:
        for method in ("qNEHVI", "NSGA2"):
            b = finals.get(method)
            if not b:
                continue
            try:
                _, p = mannwhitneyu(a, b, alternative="two-sided")
                summary["mannwhitney"][f"DALIv2MOO_vs_{method}"] = {
                    "p_two_sided": float(p),
                    "dali_mean": float(np.mean(a)), "other_mean": float(np.mean(b))}
            except ValueError as e:
                summary["mannwhitney"][f"DALIv2MOO_vs_{method}"] = {"error": str(e)}
    out = os.path.join(args.outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
