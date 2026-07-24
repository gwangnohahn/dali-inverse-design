"""Fair unified compute-speed benchmark (prompt D; reviewer 1-7 / 2-5; MOO efficiency claim).

Earlier wall-clock numbers were measured under multi-process contention (absolute values
inflated ~1.5-2x), so they are not comparable across experiments. This script re-measures
per-eval timing CLEANLY:

  * SINGLE process, ONE method x seed at a time (no parallelism) -- enforced by running
    everything inside this one sequential script.
  * Identical thread count for every method: OMP/MKL/OPENBLAS env vars + torch.set_num_threads
    + xgboost n_jobs all set to THREADS (default 4).
  * A global warm-up runs every heavy library once before any measurement.

Per cycle we record: cycle_time_sec (total), train_time_sec (model refit),
sample_or_acq_time_sec (generation/acquisition), oracle_time_sec (XGBoost eval, common to
all methods, logged separately), n_eval_this_cycle, n_eval_cumulative, and the key metric
per_eval_sec = cycle_time_sec / n_eval_this_cycle.

Budgets are small (speed needs no convergence): batch 12 cycles, serial/Diff-BBO 20 evals,
SAASBO 6 cycles, MOO 8 cycles.

Output: results/timing_benchmark/  (per-run CSV + summary.json with env metadata).
"""

import os

THREADS = int(os.environ.get("BENCH_THREADS", "4"))
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = str(THREADS)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import platform  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.utils.data  # noqa: E402
from sklearn.multioutput import MultiOutputRegressor  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

torch.set_num_threads(THREADS)

from ml.model import FCNN, CondDiffu  # noqa: E402
from util.data import Dataset  # noqa: E402
from run_so_experiments import (  # noqa: E402
    DATASETS, COMMON, objective_value, warm_start_indices,
    comp_uncertainty_knn, greedy_diverse_batch,
)
from run_dali_v2 import (  # noqa: E402
    V2, adaptive_pi, greedy_select_v2, train_verifier_ensemble, verifier_predict,
)
from run_diffbbo import CFGDiffusion, train_member, DIFFBBO  # noqa: E402

device = torch.device("cpu")
DEFAULT_SEEDS = [43, 77, 777]


# ---------------------------------------------------------------------------
# Shared data / oracle (oracle uses n_jobs=THREADS for fairness)
# ---------------------------------------------------------------------------
def load_problem_fair(ds_cfg):
    df = pd.read_excel(ds_cfg["file"])
    comp_all = df.iloc[:, ds_cfg["cond_idx"]].values.astype(float)
    perf_all = df.iloc[:, ds_cfg["perf_idx"]].values.astype(float)
    oracle = MultiOutputRegressor(
        XGBRegressor(objective="reg:squarederror", n_estimators=200, max_depth=4,
                     random_state=0, n_jobs=THREADS, verbosity=0)
    )
    oracle.fit(comp_all, perf_all)
    return comp_all, perf_all, oracle


class OracleTimer:
    """Wraps oracle.predict to accumulate oracle time into the current cycle."""
    def __init__(self, oracle):
        self.oracle = oracle
        self.acc = 0.0

    def predict(self, X):
        t = time.perf_counter()
        out = self.oracle.predict(X)
        self.acc += time.perf_counter() - t
        return out

    def reset(self):
        self.acc = 0.0


def row(cycle, n_this, n_cum, cyc_t, train_t, samp_t, orac_t):
    return {"cycle": cycle, "n_eval_this_cycle": n_this, "n_eval_cumulative": n_cum,
            "cycle_time_sec": cyc_t, "train_time_sec": train_t,
            "sample_or_acq_time_sec": samp_t, "oracle_time_sec": orac_t,
            "per_eval_sec": cyc_t / max(1, n_this)}


# ===========================================================================
# SO methods (timed)
# ===========================================================================
def t_random(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    rng = np.random.RandomState(seed)
    lb, ub = comp_all.min(0), comp_all.max(0)
    nc = len(ds_cfg["cond_idx"])
    ot = OracleTimer(oracle)
    rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        cands = rng.uniform(lb, ub, size=(batch, nc))
        ot.predict(cands)
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, 0.0, 0.0, ot.acc))
    return rows


def t_bo(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from skopt import Optimizer
    from skopt.space import Real
    from skopt.learning import GaussianProcessRegressor
    from skopt.learning.gaussian_process.kernels import Matern
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    init_c, init_p = comp_all[idx], perf_all[idx]
    sx = MinMaxScaler().fit(init_c)
    lbn = sx.transform([comp_all.min(0)])[0]; ubn = sx.transform([comp_all.max(0)])[0]
    space = [Real(lbn[i], ubn[i]) for i in range(len(ds_cfg["cond_idx"]))]
    gpr = GaussianProcessRegressor(kernel=Matern(nu=2.5), normalize_y=True, alpha=1e-10,
                                   n_restarts_optimizer=5, random_state=seed)
    opt = Optimizer(space, base_estimator=gpr, random_state=seed, n_initial_points=0,
                    initial_point_generator="random")
    opt.tell(sx.transform(init_c).tolist(),
             [-objective_value(p, direction, weights) for p in init_p])
    ot = OracleTimer(oracle)
    rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        ta = time.perf_counter()
        cn = opt.ask(n_points=batch)
        acq_t = time.perf_counter() - ta
        cr = sx.inverse_transform(cn)
        pp = ot.predict(cr)
        losses = [-objective_value(p, direction, weights) for p in pp]
        tt = time.perf_counter()
        opt.tell(cn, losses)
        train_t = time.perf_counter() - tt
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


def _dali_setup(ds_cfg, seed, comp_all, perf_all):
    np.random.seed(seed); torch.manual_seed(seed)
    n_perf, n_cond = len(ds_cfg["perf_idx"]), len(ds_cfg["cond_idx"])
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
    od = torch.optim.AdamW(diffu.parameters(), lr=5e-4, weight_decay=5e-6)
    for _ in range(200):
        diffu.fit(loader, od)
    return ds, pred, op, lf, diffu, od, xm, xs, ym, ys, n_perf, n_cond


def t_dali(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch,
           use_verifier, use_adaptive_pi):
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    clip_lb, clip_ub = comp_all.min(0), comp_all.max(0)
    ds, pred, op, lf, diffu, od, xm, xs, ym, ys, n_perf, n_cond = _dali_setup(
        ds_cfg, seed, comp_all, perf_all)
    verifiers = []
    if use_verifier:
        for i in range(V2["n_verifiers"]):
            torch.manual_seed(seed * 100 + i)
            m = FCNN(n_cond, n_perf, ds).to(device)
            verifiers.append((m, torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-6)))
        torch.manual_seed(seed)
        train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 200)
    ot = OracleTimer(oracle)
    rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        ptr = ds.x.numpy() * xs + xm
        lb, ub = ptr.min(0), ptr.max(0)
        targets = np.random.uniform(lb, ub, size=(COMMON["num_target_candidates"], n_perf))
        pi = adaptive_pi(c, cycles) if use_adaptive_pi else COMMON["candidate_score_percentile"]
        sc = np.array([objective_value(t, direction, weights) for t in targets])
        targets = targets[sc >= np.percentile(sc, pi)]
        if targets.shape[0] == 0:
            targets = np.random.uniform(lb, ub, size=(10, n_perf))
        ts = time.perf_counter()
        allc = []
        for cx in targets:
            cn = (cx - xm) / xs
            ct_t = torch.tensor(cn, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                cnr = diffu.predict(ct_t).numpy()[0]
                allc.append(np.clip((cnr * ys + ym)[0], clip_lb, clip_ub))
        allc = np.array(allc)
        cnorm = (allc - ym) / ys
        if use_verifier:
            ep = verifier_predict(verifiers, torch.tensor(cnorm, dtype=torch.float32, device=device))
            epr = ep * xs + xm
            eo = (epr * np.asarray(direction, float)) @ np.asarray(weights, float)
            P, U = eo.mean(0), eo.std(0)
            keep = np.argsort(-P)[:max(batch, int(np.ceil(cnorm.shape[0] * V2["verifier_keep_frac"])))]
            sl = greedy_select_v2(cnorm[keep], P[keep], U[keep], batch, V2["w_perf"],
                                  COMMON["alpha_uncertainty"])
            sel = keep[sl]
        else:
            tcr = (ds.y.numpy() * ys + ym).reshape(-1, comp_all.shape[1])
            U = comp_uncertainty_knn(cnorm, (tcr - ym) / ys, k=COMMON["knn_k"])
            sel = greedy_diverse_batch(cnorm, U, batch, COMMON["alpha_uncertainty"])
        sample_t = time.perf_counter() - ts
        for li in sel:
            cr = allc[li]
            pp = ot.predict(cr.reshape(1, -1))[0]
            ds.x = torch.cat([ds.x, torch.tensor((pp - xm) / xs, dtype=torch.float)], 0)
            ds.y = torch.cat([ds.y, torch.tensor((cr - ym) / ys, dtype=torch.float)], 0)
        tt = time.perf_counter()
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(50):
            pred.fit(loader, op, lf)
        for _ in range(50):
            diffu.fit(loader, od)
        if use_verifier:
            train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 50)
        train_t = time.perf_counter() - tt
        cum += len(sel)
        rows.append(row(c + 1, len(sel), cum, time.perf_counter() - t0, train_t, sample_t, ot.acc))
    return rows


def t_turbo(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from run_new_baselines import TurboState, update_turbo_state, turbo_generate_batch
    np.random.seed(seed); torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    lb, ub = comp_all.min(0), comp_all.max(0); dim = len(ds_cfg["cond_idx"])
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    X = torch.tensor((comp_all[idx] - lb) / (ub - lb), dtype=torch.double)
    Y = torch.tensor(np.array([objective_value(p, direction, weights) for p in perf_all[idx]]),
                     dtype=torch.double).unsqueeze(-1)
    st = TurboState(dim=dim, batch_size=batch); st.best_value = float(Y.max())
    ot = OracleTimer(oracle); rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        tt = time.perf_counter()
        model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        train_t = time.perf_counter() - tt
        ta = time.perf_counter()
        Xn = turbo_generate_batch(st, model, X, Y.squeeze(-1), batch,
                                  min(5000, max(2000, 200 * dim)), seed * 1000 + c)
        acq_t = time.perf_counter() - ta
        Xr = Xn.numpy() * (ub - lb) + lb
        pp = ot.predict(Xr)
        yn = np.array([objective_value(p, direction, weights) for p in pp])
        Yn = torch.tensor(yn, dtype=torch.double).unsqueeze(-1)
        st = update_turbo_state(st, Yn)
        X = torch.cat([X, Xn], 0); Y = torch.cat([Y, Yn], 0)
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


def t_saasbo(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_fully_bayesian_model_nuts
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.optim import optimize_acqf
    np.random.seed(seed); torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    lb, ub = comp_all.min(0), comp_all.max(0); dim = len(ds_cfg["cond_idx"])
    bounds = torch.stack([torch.zeros(dim, dtype=torch.double), torch.ones(dim, dtype=torch.double)])
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    X = torch.tensor((comp_all[idx] - lb) / (ub - lb), dtype=torch.double)
    Y = torch.tensor(np.array([objective_value(p, direction, weights) for p in perf_all[idx]]),
                     dtype=torch.double).unsqueeze(-1)
    ot = OracleTimer(oracle); rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        tt = time.perf_counter()
        model = SaasFullyBayesianSingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
        fit_fully_bayesian_model_nuts(model, warmup_steps=256, num_samples=128,
                                      thinning=16, disable_progbar=True)
        train_t = time.perf_counter() - tt
        ta = time.perf_counter()
        acqf = qLogExpectedImprovement(model=model, best_f=Y.max())
        Xn, _ = optimize_acqf(acqf, bounds=bounds, q=batch, num_restarts=10, raw_samples=256)
        acq_t = time.perf_counter() - ta
        Xr = Xn.detach().numpy() * (ub - lb) + lb
        pp = ot.predict(Xr)
        yn = np.array([objective_value(p, direction, weights) for p in pp])
        X = torch.cat([X, Xn.detach()], 0)
        Y = torch.cat([Y, torch.tensor(yn, dtype=torch.double).unsqueeze(-1)], 0)
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


def t_ga(ds_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from run_new_baselines import SurrogateProblem
    from pymoo.algorithms.soo.nonconvex.ga import GA as PymooGA
    from pymoo.optimize import minimize as pymoo_minimize
    np.random.seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    lb, ub = comp_all.min(0), comp_all.max(0)
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    Xo, Po = comp_all[idx].copy(), perf_all[idx].copy()
    ot = OracleTimer(oracle); rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        tt = time.perf_counter()
        sur = MultiOutputRegressor(XGBRegressor(objective="reg:squarederror", n_estimators=200,
                                                max_depth=4, random_state=seed, n_jobs=THREADS,
                                                verbosity=0))
        sur.fit(Xo, Po)
        train_t = time.perf_counter() - tt
        ta = time.perf_counter()
        res = pymoo_minimize(SurrogateProblem(sur, direction, weights, lb, ub),
                             PymooGA(pop_size=50, eliminate_duplicates=True),
                             ("n_gen", 30), seed=seed * 1000 + c, verbose=False)
        acq_t = time.perf_counter() - ta
        pX, pF = res.pop.get("X"), res.pop.get("F").flatten()
        chosen = []
        for i in np.argsort(pF):
            x = pX[i]
            if all(np.linalg.norm(x - cc) > 1e-8 for cc in chosen):
                chosen.append(x)
            if len(chosen) == batch:
                break
        chosen = np.array(chosen)
        pp = ot.predict(chosen)
        Xo = np.vstack([Xo, chosen]); Po = np.vstack([Po, pp])
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


def t_diffbbo(ds_cfg, seed, comp_all, perf_all, oracle, rounds, batch):
    np.random.seed(seed); torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    nc = len(ds_cfg["cond_idx"]); lb, ub = comp_all.min(0), comp_all.max(0)
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    co, po = comp_all[idx].astype(float), perf_all[idx].astype(float)
    oo = np.array([objective_value(p, direction, weights) for p in po])
    cm, cs = co.mean(0, keepdims=True), co.std(0, keepdims=True) + 1e-8
    omin, orng = oo.min(), (oo.max() - oo.min()) + 1e-8
    nx = lambda c: (c - cm) / cs
    dx = lambda x: x * cs + cm
    no = lambda o: (o - omin) / orng
    best = float(oo.max())
    ens = [CFGDiffusion(nc, DIFFBBO["num_steps"], DIFFBBO["hidden"]).to(device)
           for _ in range(DIFFBBO["ensemble"])]
    Xt = torch.tensor(nx(co), dtype=torch.float); Yt = torch.tensor(no(oo).reshape(-1, 1), dtype=torch.float)
    for mi, m in enumerate(ens):
        torch.manual_seed(seed * 100 + mi); train_member(m, Xt, Yt, DIFFBBO["init_epochs"], DIFFBBO["lr"])
    torch.manual_seed(seed)
    gw, nu = DIFFBBO["guidance_weight"], DIFFBBO["n_unc_samples"]
    ot = OracleTimer(oracle); rows, cum = [], 0
    for r in range(rounds):
        ot.reset(); t0 = time.perf_counter()
        ta = time.perf_counter()
        phi = no(best); cy = np.array([w * phi for w in DIFFBBO["weights"]])
        alpha = []
        for c1 in cy:
            yin = torch.full((nu, 1), float(c1), dtype=torch.float)
            mm = [float(torch.norm(m.sample(yin, gw), dim=1).mean()) for m in ens]
            alpha.append(c1 - float(np.var(mm)))
        ystar = float(cy[int(np.argmax(alpha))])
        mp = ens[np.random.randint(len(ens))]
        xs_ = mp.sample(torch.full((batch, 1), ystar, dtype=torch.float), gw)
        acq_t = time.perf_counter() - ta
        cr = np.clip(dx(xs_.numpy()), lb, ub)
        pp = ot.predict(cr)
        for p in pp:
            best = max(best, objective_value(p, direction, weights))
        co = np.vstack([co, cr]); oo = np.append(oo, [objective_value(p, direction, weights) for p in pp])
        tt = time.perf_counter()
        Xt = torch.tensor(nx(co), dtype=torch.float); Yt = torch.tensor(no(oo).reshape(-1, 1), dtype=torch.float)
        for m in ens:
            train_member(m, Xt, Yt, DIFFBBO["round_epochs"], DIFFBBO["lr"])
        train_t = time.perf_counter() - tt
        cum += batch
        rows.append(row(r + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


# ===========================================================================
# MOO methods (timed)
# ===========================================================================
def t_qnehvi(ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.optim import optimize_acqf
    np.random.seed(seed); torch.manual_seed(seed)
    od, odir = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]
    lb, ub = comp_all.min(0), comp_all.max(0); dim = len(ds_cfg["cond_idx"])
    bounds = torch.stack([torch.zeros(dim, dtype=torch.double), torch.ones(dim, dtype=torch.double)])
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    X = torch.tensor((comp_all[idx] - lb) / (ub - lb), dtype=torch.double)
    Ymax = perf_all[idx][:, od] * np.asarray(odir, float)
    Y = torch.tensor(Ymax, dtype=torch.double)
    nad = Y.min(0).values; rng = Y.max(0).values - nad; ref = (nad - 0.01 * rng).tolist()
    ot = OracleTimer(oracle); rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        tt = time.perf_counter()
        models = []
        for j in range(Y.shape[1]):
            m = SingleTaskGP(X, Y[:, j:j + 1], outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m)); models.append(m)
        model = ModelListGP(*models)
        train_t = time.perf_counter() - tt
        ta = time.perf_counter()
        acqf = qLogNoisyExpectedHypervolumeImprovement(model=model, ref_point=ref,
                                                       X_baseline=X, prune_baseline=True, alpha=0.1)
        Xn, _ = optimize_acqf(acqf, bounds=bounds, q=batch, num_restarts=5, raw_samples=64,
                              sequential=True)
        acq_t = time.perf_counter() - ta
        Xn = Xn.detach()
        Xr = Xn.numpy() * (ub - lb) + lb
        pp = ot.predict(Xr)
        Yn = torch.tensor(pp[:, od] * np.asarray(odir, float), dtype=torch.double)
        X = torch.cat([X, Xn], 0); Y = torch.cat([Y, Yn], 0)
        cum += batch
        rows.append(row(c + 1, batch, cum, time.perf_counter() - t0, train_t, acq_t, ot.acc))
    return rows


def t_nsga2(ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, gens, pop):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize as pymoo_minimize
    from run_moo_baselines import to_min_space, pareto_front_idx
    np.random.seed(seed)
    od, odir = moo_cfg["obj_dims"], np.asarray(moo_cfg["obj_dirs"], float)
    lb, ub = comp_all.min(0), comp_all.max(0)
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    wc, wp = comp_all[idx], perf_all[idx]
    ot = OracleTimer(oracle)
    timing = {"acc": []}

    class P(Problem):
        def __init__(self):
            super().__init__(n_var=len(lb), n_obj=len(od), xl=lb, xu=ub)
        def _evaluate(self, X, out, *a, **k):
            pp = ot.predict(X)
            out["F"] = pp[:, od] * (-odir)

    ws = to_min_space(wp, od, moo_cfg["obj_dirs"]); fr = pareto_front_idx(ws)
    rng = np.random.RandomState(seed)
    if len(fr) >= pop:
        ix = fr[:pop]
    else:
        rest = np.setdiff1d(np.arange(len(wc)), fr)
        ix = np.concatenate([fr, rng.choice(rest, pop - len(fr), replace=False)])
    algo = NSGA2(pop_size=pop, sampling=wc[ix], eliminate_duplicates=True)
    rows = []; state = {"g": 0, "t": time.perf_counter(), "cum": 0}

    def cb(alg):
        g = alg.n_gen
        if g is None or g <= state["g"]:
            return
        state["g"] = g
        now = time.perf_counter(); ct = now - state["t"]; state["t"] = now
        # generation 1 = initial pop eval (pop evals); subsequent = pop offspring
        n_this = pop
        state["cum"] += n_this
        rows.append(row(g, n_this, state["cum"], ct, 0.0, ct - ot.acc, ot.acc))
        ot.reset()

    ot.reset(); state["t"] = time.perf_counter()
    pymoo_minimize(P(), algo, ("n_gen", gens), seed=int(seed), verbose=False, callback=cb)
    return rows


def t_dali_moo(ds_cfg, moo_cfg, seed, comp_all, perf_all, oracle, cycles, batch):
    from run_moo_baselines import to_min_space, pareto_front_idx
    from run_dali_moo_v2 import adaptive_eps, eps_nondominated_idx, net_domination_score, MAX_TARGETS
    from run_dali_moo import MOO_DALI
    np.random.seed(seed); torch.manual_seed(seed)
    od, odir = moo_cfg["obj_dims"], moo_cfg["obj_dirs"]
    clip_lb, clip_ub = comp_all.min(0), comp_all.max(0)
    ds, pred, op, lf, diffu, odf, xm, xs, ym, ys, n_perf, n_cond = _dali_setup(
        ds_cfg, seed, comp_all, perf_all)
    verifiers = []
    for i in range(V2["n_verifiers"]):
        torch.manual_seed(seed * 100 + i)
        m = FCNN(n_cond, n_perf, ds).to(device)
        verifiers.append((m, torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-6)))
    torch.manual_seed(seed)
    train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 200)
    idx = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    perf_train = perf_all[idx]
    proposed = []
    ot = OracleTimer(oracle); rows, cum = [], 0
    for c in range(cycles):
        ot.reset(); t0 = time.perf_counter()
        ptr = ds.x.numpy() * xs + xm; lb, ub = ptr.min(0), ptr.max(0)
        targets = np.random.uniform(lb, ub, size=(MOO_DALI["num_target_candidates"], n_perf))
        eps = adaptive_eps(c, cycles)
        keep = eps_nondominated_idx(to_min_space(targets, od, odir), eps)
        targets = targets[keep]
        if targets.shape[0] == 0:
            targets = np.random.uniform(lb, ub, size=(10, n_perf))
        if targets.shape[0] > MAX_TARGETS:
            targets = targets[np.random.choice(targets.shape[0], MAX_TARGETS, replace=False)]
        ts = time.perf_counter()
        allc = []
        for cx in targets:
            ct_t = torch.tensor((cx - xm) / xs, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                allc.append(np.clip((diffu.predict(ct_t).numpy()[0] * ys + ym)[0], clip_lb, clip_ub))
        allc = np.array(allc); cnorm = (allc - ym) / ys
        ep = verifier_predict(verifiers, torch.tensor(cnorm, dtype=torch.float32, device=device))
        emean = (ep * xs + xm).mean(0)
        cmin = to_min_space(emean, od, odir)
        eeach = np.stack([to_min_space((ep * xs + xm)[e], od, odir) for e in range(ep.shape[0])], 0)
        U = eeach.std(0).mean(1)
        known = np.vstack([perf_train] + ([np.asarray(proposed)] if proposed else []))
        P = net_domination_score(cmin, to_min_space(known, od, odir))
        keep = np.argsort(-P)[:max(batch, int(np.ceil(cnorm.shape[0] * V2["verifier_keep_frac"])))]
        sl = greedy_select_v2(cnorm[keep], P[keep], U[keep], batch, V2["w_perf"],
                              COMMON["alpha_uncertainty"])
        sel = keep[sl]
        sample_t = time.perf_counter() - ts
        for li in sel:
            cr = allc[li]; pp = ot.predict(cr.reshape(1, -1))[0]; proposed.append(pp)
            ds.x = torch.cat([ds.x, torch.tensor((pp - xm) / xs, dtype=torch.float)], 0)
            ds.y = torch.cat([ds.y, torch.tensor((cr - ym) / ys, dtype=torch.float)], 0)
        tt = time.perf_counter()
        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(50):
            pred.fit(loader, op, lf)
        for _ in range(50):
            diffu.fit(loader, odf)
        train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 50)
        train_t = time.perf_counter() - tt
        cum += len(sel)
        rows.append(row(c + 1, len(sel), cum, time.perf_counter() - t0, train_t, sample_t, ot.acc))
    return rows


# ===========================================================================
# Registry + orchestration
# ===========================================================================
def warmup():
    """Touch every heavy library once so measurements aren't polluted by first-call init."""
    x = torch.randn(32, 4)
    net = FCNN(4, 3, None)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(); (net(x).pow(2).mean()).backward(); opt.step()
    XGBRegressor(n_estimators=10, n_jobs=THREADS).fit(np.random.rand(40, 4), np.random.rand(40))
    try:
        from botorch.models import SingleTaskGP
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from botorch.models.transforms import Standardize
        Xb = torch.rand(20, 3, dtype=torch.double); Yb = torch.rand(20, 1, dtype=torch.double)
        m = SingleTaskGP(Xb, Yb, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
    except Exception as e:
        print("warmup gp skip:", e)
    print("[warmup] done", flush=True)


SO_METHODS = {
    "Random":       lambda *a: t_random(*a),
    "BO":           lambda *a: t_bo(*a),
    "TuRBO":        lambda *a: t_turbo(*a),
    "GA":           lambda *a: t_ga(*a),
    "SAASBO":       lambda *a: t_saasbo(*a),
    "DALIv1_batch": lambda *a: t_dali(*a, use_verifier=False, use_adaptive_pi=False),
    "DALIv2_batch": lambda *a: t_dali(*a, use_verifier=True, use_adaptive_pi=True),
}
# serial methods take 'rounds' as the cycle count, batch=1
SERIAL_METHODS = {
    "DALIv2_serial": lambda *a: t_dali(*a, use_verifier=True, use_adaptive_pi=True),
    "DiffBBO_serial": lambda *a: t_diffbbo(*a),
}
MOO_METHODS = {
    "DALIv2_MOO": t_dali_moo,
    "qNEHVI": t_qnehvi,
    "NSGA2": t_nsga2,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-datasets", default="methane_conv,power_plant")
    ap.add_argument("--moo-datasets", default="methane_conv,steel_fatigue")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--batch-cycles", type=int, default=12)
    ap.add_argument("--serial-rounds", type=int, default=20)
    ap.add_argument("--saasbo-cycles", type=int, default=6)
    ap.add_argument("--moo-cycles", type=int, default=8)
    ap.add_argument("--outdir", default="../results/timing_benchmark")
    ap.add_argument("--phase", default="all", choices=["all", "so", "moo", "summary"])
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    so_ds = [d for d in args.so_datasets.split(",") if d]
    moo_ds = [d for d in args.moo_datasets.split(",") if d]
    os.makedirs(args.outdir, exist_ok=True)

    if args.phase in ("all", "so", "moo"):
        warmup()

    def save(method, mode, ds, seed, rows):
        df = pd.DataFrame(rows)
        df.insert(0, "method", method); df.insert(1, "mode", mode)
        df.insert(2, "dataset", ds); df.insert(3, "seed", seed)
        df.to_csv(os.path.join(args.outdir, f"{method}_{ds}_seed{seed}.csv"), index=False)

    if args.phase in ("all", "so"):
        from run_so_experiments import DATASETS as DS
        for ds in so_ds:
            comp, perf, oracle = load_problem_fair(DS[ds])
            for seed in seeds:
                for name, fn in SO_METHODS.items():
                    cyc = args.saasbo_cycles if name == "SAASBO" else args.batch_cycles
                    print(f"[SO ] {name} {ds} s{seed} ({cyc}cyc) ...", flush=True)
                    rows = fn(DS[ds], seed, comp, perf, oracle, cyc, COMMON["batch_size"])
                    save(name, "SO", ds, seed, rows)
                for name, fn in SERIAL_METHODS.items():
                    print(f"[SO ] {name} {ds} s{seed} ({args.serial_rounds}r) ...", flush=True)
                    rows = fn(DS[ds], seed, comp, perf, oracle, args.serial_rounds, 1)
                    save(name, "SO", ds, seed, rows)

    if args.phase in ("all", "moo"):
        from run_so_experiments import DATASETS as DS
        from run_moo_baselines import MOO_PROBLEMS
        for ds in moo_ds:
            comp, perf, oracle = load_problem_fair(DS[ds])
            mcfg = MOO_PROBLEMS[ds]
            for seed in seeds:
                for name in ["DALIv2_MOO", "qNEHVI"]:
                    print(f"[MOO] {name} {ds} s{seed} ({args.moo_cycles}cyc) ...", flush=True)
                    rows = MOO_METHODS[name](DS[ds], mcfg, seed, comp, perf, oracle,
                                             args.moo_cycles, COMMON["batch_size"])
                    save(name, "MOO", ds, seed, rows)
                print(f"[MOO] NSGA2 {ds} s{seed} ...", flush=True)
                rows = t_nsga2(DS[ds], mcfg, seed, comp, perf, oracle, args.moo_cycles + 1, 10)
                save("NSGA2", "MOO", ds, seed, rows)

    build_summary(args.outdir, seeds)


def build_summary(outdir, seeds):
    import glob
    files = glob.glob(os.path.join(outdir, "*_seed*.csv"))
    by = {}
    for f in files:
        df = pd.read_csv(f)
        if df.empty:
            continue
        m = df["method"].iloc[0]; mode = df["mode"].iloc[0]; ds = df["dataset"].iloc[0]
        # exclude warmup cycle 1 for steady-state per-eval; keep all for curves
        steady = df[df["cycle"] >= 2] if len(df) >= 2 else df
        key = (m, mode, ds)
        by.setdefault(key, {"per_eval": [], "oracle": [], "train": [], "acq": [], "cyc": []})
        by[key]["per_eval"].extend(steady["per_eval_sec"].tolist())
        by[key]["oracle"].extend((steady["oracle_time_sec"] / steady["n_eval_this_cycle"]).tolist())
        by[key]["train"].extend(steady["train_time_sec"].tolist())
        by[key]["acq"].extend(steady["sample_or_acq_time_sec"].tolist())
        by[key]["cyc"].extend(steady["cycle_time_sec"].tolist())
    summary = {
        "env": {"cpu_cores": os.cpu_count(), "threads_fixed": THREADS, "single_process": True,
                "platform": platform.platform(), "note": "cycle 1 excluded from per-eval "
                "steady-state stats (warmup); oracle_time logged separately; n_jobs=threads."},
        "seeds": seeds, "results": {},
    }
    for (m, mode, ds), v in sorted(by.items()):
        summary["results"].setdefault(mode, {}).setdefault(ds, {})[m] = {
            "per_eval_sec_mean": float(np.mean(v["per_eval"])),
            "per_eval_sec_std": float(np.std(v["per_eval"], ddof=1)) if len(v["per_eval"]) > 1 else 0.0,
            "oracle_per_eval_sec_mean": float(np.mean(v["oracle"])),
            "train_time_sec_mean": float(np.mean(v["train"])),
            "acq_sample_time_sec_mean": float(np.mean(v["acq"])),
            "cycle_time_sec_mean": float(np.mean(v["cyc"])),
            "n_obs": len(v["per_eval"]),
        }
    out = os.path.join(outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
