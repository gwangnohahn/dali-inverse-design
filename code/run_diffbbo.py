"""Diff-BBO (Wu et al. 2024, arXiv:2407.00610) reimplementation + DALI comparison.

Reviewer-1's main reject reason was lack of differentiation from Diffusion-BBO. This
reimplements Diff-BBO faithfully and compares it head-to-head with DALI v2 (serial B=1
and batch B=5) under an identical protocol: warm start 200, 100 total oracle evals,
shared XGBoost oracle, same scalar objective.

Diff-BBO core (Algorithm 1 + Eq. 8):
  - conditional diffusion p(x | scalar y) trained with classifier-free guidance (CFG)
  - ensemble of M models for epistemic uncertainty
  - UaE acquisition: y* = argmax_y [ y - Var_members(E_x[||x||]) ],
    candidate targets y in {w * phi : w in {0.6,0.7,0.8,0.9,1.0}}, phi = current best
  - sample N designs from p(x|y*), query oracle (serial here: N=1 per round, 100 rounds)

Fairness choices (matched to DALI; see implementation_notes.md):
  - diffusion backbone capacity, T=200 steps, linear beta schedule == DALI CondDiffu
  - ensemble M=5 == DALI v2 verifier ensemble
  - generated designs clipped to physical bounds == DALI
  - scalar objective conditioning min-max normalized on warm-start range (handles
    minimization / negative objectives, e.g. steel fatigue)

Diff-BBO conditions on a SCALAR objective -> it cannot represent multi-objective targets,
so MOO problems are runnable by DALI only (noted in summary).

Output: results/diffbbo_comparison/  (CSV: method,dataset,seed,iteration,best_value,cycle_time_sec)
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import mannwhitneyu

from run_so_experiments import (
    DATASETS, COMMON, DEFAULT_SEEDS, objective_value, load_problem,
    warm_start_indices, auc_of,
)

device = torch.device("cpu")

DIFFBBO = {
    "num_steps": 200,          # T, == DALI CondDiffu
    "hidden": 128,
    "ensemble": 5,             # M
    "p_uncond": 0.1,           # CFG masking prob
    "guidance_weight": 2.0,    # CFG sampling guidance
    "weights": [0.6, 0.7, 0.8, 0.9, 1.0],   # candidate target multipliers (paper)
    "n_unc_samples": 8,        # designs per member to estimate epistemic uncertainty
    "init_epochs": 120,
    "round_epochs": 25,        # warm-continue retrain per round
    "rounds": 100,             # serial: N=1 per round -> 100 oracle evals
    "lr": 5e-4,
}


def make_beta_schedule(T, start=1e-5, end=1e-2):
    return torch.linspace(start, end, T)


class CFGDiffusion(nn.Module):
    """Scalar-conditioned DDPM with classifier-free guidance (MLP backbone)."""

    def __init__(self, dim_x, num_steps, hidden):
        super().__init__()
        self.dim_x = dim_x
        self.T = num_steps
        betas = make_beta_schedule(num_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alpha_bar", torch.cumprod(1.0 - betas, dim=0))
        self.t_embed = nn.Embedding(num_steps, hidden)
        self.y_embed = nn.Linear(1, hidden)
        self.null_y = nn.Parameter(torch.randn(hidden) * 0.1)  # learned CFG null token
        self.net = nn.Sequential(
            nn.Linear(dim_x + 2 * hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim_x),
        )

    def eps(self, x_t, t, y, cond_mask):
        te = self.t_embed(t)
        ye = self.y_embed(y)
        ye = torch.where(cond_mask.unsqueeze(1), ye, self.null_y.expand_as(ye))
        return self.net(torch.cat([x_t, te, ye], dim=1))

    def loss(self, x0, y):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].unsqueeze(1)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise
        cond_mask = torch.rand(B, device=x0.device) > DIFFBBO["p_uncond"]
        eps_pred = self.eps(x_t, t, y, cond_mask)
        return torch.mean((noise - eps_pred) ** 2)

    @torch.no_grad()
    def sample(self, y, guidance_weight):
        """y: (B,1) normalized target. Returns (B, dim_x)."""
        B = y.shape[0]
        x_t = torch.randn(B, self.dim_x, device=y.device)
        cond_t = torch.ones(B, dtype=torch.bool, device=y.device)
        uncond_t = torch.zeros(B, dtype=torch.bool, device=y.device)
        for t in reversed(range(self.T)):
            tt = torch.full((B,), t, dtype=torch.long, device=y.device)
            eps_c = self.eps(x_t, tt, y, cond_t)
            eps_u = self.eps(x_t, tt, y, uncond_t)
            eps = (1 + guidance_weight) * eps_c - guidance_weight * eps_u
            beta_t = self.betas[t]
            ab_t = self.alpha_bar[t]
            alpha_t = self.alphas[t]
            mean = (x_t - (beta_t / torch.sqrt(1 - ab_t)) * eps) / torch.sqrt(alpha_t)
            if t > 0:
                x_t = mean + torch.sqrt(beta_t) * torch.randn_like(x_t)
            else:
                x_t = mean
        return x_t


def train_member(model, X, Y, epochs, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    n = X.shape[0]
    bs = min(64, n)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = model.loss(X[idx], Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def run_diffbbo(ds_name, ds_cfg, seed, comp_all, perf_all, oracle, rounds):
    np.random.seed(seed)
    torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    n_cond = len(ds_cfg["cond_idx"])

    lb = comp_all.min(axis=0)
    ub = comp_all.max(axis=0)

    idx_init = warm_start_indices(comp_all.shape[0], COMMON["initial_train_size"], seed)
    comp_obs = comp_all[idx_init].astype(float)              # raw designs
    perf_obs = perf_all[idx_init].astype(float)
    obj_obs = np.array([objective_value(p, direction, weights) for p in perf_obs])

    # design normalization (to ~unit scale) and objective min-max on warm start
    c_mean = comp_obs.mean(axis=0, keepdims=True)
    c_std = comp_obs.std(axis=0, keepdims=True) + 1e-8
    o_min, o_max = obj_obs.min(), obj_obs.max()
    o_rng = (o_max - o_min) + 1e-8

    def norm_x(c):
        return (c - c_mean) / c_std

    def denorm_x(xn):
        return xn * c_std + c_mean

    def norm_obj(o):
        return (o - o_min) / o_rng

    best = float(obj_obs.max())
    rows = []

    # initial ensemble training
    ens = [CFGDiffusion(n_cond, DIFFBBO["num_steps"], DIFFBBO["hidden"]).to(device)
           for _ in range(DIFFBBO["ensemble"])]
    Xt = torch.tensor(norm_x(comp_obs), dtype=torch.float)
    Yt = torch.tensor(norm_obj(obj_obs).reshape(-1, 1), dtype=torch.float)
    for m_i, m in enumerate(ens):
        torch.manual_seed(seed * 100 + m_i)
        train_member(m, Xt, Yt, DIFFBBO["init_epochs"], DIFFBBO["lr"])
    torch.manual_seed(seed)

    gw = DIFFBBO["guidance_weight"]
    n_unc = DIFFBBO["n_unc_samples"]

    for r in range(rounds):
        t0 = time.perf_counter()
        phi = norm_obj(best)  # current best in normalized objective space
        cand_y = np.array([w * phi for w in DIFFBBO["weights"]])

        # UaE acquisition: alpha(y) = y - Var_members(E_x ||x||)
        alpha_scores = []
        for cy in cand_y:
            y_in = torch.full((n_unc, 1), float(cy), dtype=torch.float)
            member_means = []
            for m in ens:
                m.eval()
                xs = m.sample(y_in, gw)              # (n_unc, n_cond) normalized
                member_means.append(float(torch.norm(xs, dim=1).mean()))
            epistemic = float(np.var(member_means))
            alpha_scores.append(cy - epistemic)
        y_star = float(cand_y[int(np.argmax(alpha_scores))])

        # query: sample N=1 design from a random ensemble member at y*
        m_pick = ens[np.random.randint(len(ens))]
        m_pick.eval()
        x_new_norm = m_pick.sample(torch.full((1, 1), y_star, dtype=torch.float), gw)
        comp_new = denorm_x(x_new_norm.numpy())[0]
        comp_new = np.clip(comp_new, lb, ub)            # physical clipping (== DALI)
        perf_new = oracle.predict(comp_new.reshape(1, -1))[0]
        obj_new = objective_value(perf_new, direction, weights)
        best = max(best, obj_new)

        # append + retrain ensemble (warm-continue)
        comp_obs = np.vstack([comp_obs, comp_new])
        obj_obs = np.append(obj_obs, obj_new)
        Xt = torch.tensor(norm_x(comp_obs), dtype=torch.float)
        Yt = torch.tensor(norm_obj(obj_obs).reshape(-1, 1), dtype=torch.float)
        for m in ens:
            train_member(m, Xt, Yt, DIFFBBO["round_epochs"], DIFFBBO["lr"])

        cycle_time = time.perf_counter() - t0
        rows.append({"iteration": r + 1, "best_value": best, "cycle_time_sec": cycle_time})
        if (r + 1) % 10 == 0 or r == 0:
            print(f"      [DiffBBO {ds_name} s{seed}] round {r+1}/{rounds}: "
                  f"{cycle_time:.1f}s best {best:.4f}", flush=True)

    return rows


# ---- DALI v2 serial (B=1) via run_dali_v2 with overridden batch/trials ----
def run_daliv2_serial(ds_name, ds_cfg, seed, comp_all, perf_all, oracle, rounds):
    import run_dali_v2
    saved_b = COMMON["batch_size"]
    COMMON["batch_size"] = 1
    try:
        rows = run_dali_v2.run_dali_v2(ds_name, ds_cfg, seed, comp_all, perf_all, oracle,
                                       trials=rounds, use_verifier=True, use_adaptive_pi=True)
    finally:
        COMMON["batch_size"] = saved_b
    return rows


METHODS = {"DiffBBO": run_diffbbo, "DALIv2serial": run_daliv2_serial}


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="DiffBBO,DALIv2serial")
    ap.add_argument("--datasets", default="methane_conv")
    ap.add_argument("--seeds", default="43,77,777,34,1004")
    ap.add_argument("--rounds", type=int, default=DIFFBBO["rounds"])
    ap.add_argument("--outdir", default="../results/diffbbo_comparison")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    rounds = args.rounds
    os.makedirs(args.outdir, exist_ok=True)

    if not args.summary_only:
        problems = {ds: load_problem(DATASETS[ds]) for ds in datasets}
        for ds_name in datasets:
            comp_all, perf_all, oracle = problems[ds_name]
            for method in methods:
                for seed in seeds:
                    tag = f"{method}_{ds_name}_seed{seed}"
                    out_path = os.path.join(args.outdir, tag + ".csv")
                    if os.path.exists(out_path):
                        print(f"[skip] {tag} (exists)", flush=True)
                        continue
                    print(f"[run ] {tag} ...", flush=True)
                    run_t0 = time.perf_counter()
                    rows = METHODS[method](ds_name, DATASETS[ds_name], seed,
                                           comp_all, perf_all, oracle, rounds)
                    wall = time.perf_counter() - run_t0
                    df = pd.DataFrame(rows)
                    df.insert(0, "method", method)
                    df.insert(1, "dataset", ds_name)
                    df.insert(2, "seed", seed)
                    df = df[["method", "dataset", "seed", "iteration", "best_value", "cycle_time_sec"]]
                    df.to_csv(out_path, index=False)
                    print(f"       done in {wall:.1f}s (final best {rows[-1]['best_value']:.4f})",
                          flush=True)

    build_summary(args.outdir, datasets, seeds, rounds)


def build_summary(outdir, datasets, seeds, rounds):
    # method -> (dir, filename pattern); DALIv2 batch reuses v2_final/so, v1 batch reuses so_runs
    sources = {
        "DiffBBO": (outdir, "DiffBBO_{ds}_seed{s}.csv"),
        "DALIv2_serial": (outdir, "DALIv2serial_{ds}_seed{s}.csv"),
        "DALIv2_batch": ("../results/v2_final/so", "DALIv2_{ds}_seed{s}.csv"),
        "DALIv1_batch": ("../results/so_runs", "DALI_{ds}_seed{s}.csv"),
    }
    summary = {"config": {**DIFFBBO, "rounds": rounds, "seeds": seeds},
               "note": "Diff-BBO conditions on a scalar objective and cannot represent "
                       "multi-objective targets; MOO problems are runnable by DALI only.",
               "results": {}, "daliv2serial_vs_diffbbo_mannwhitney": {}}
    for ds in datasets:
        summary["results"][ds] = {}
        finals_by = {}
        for label, (base, pat) in sources.items():
            finals, aucs, cyc, percyc = [], [], [], []
            for s in seeds:
                path = os.path.join(base, pat.format(ds=ds, s=s))
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path).sort_values("iteration")
                finals.append(float(df["best_value"].iloc[-1]))
                aucs.append(auc_of(df["best_value"].values))
                cyc.append(float(df["cycle_time_sec"].sum()))
                percyc.append(float(df["cycle_time_sec"].mean()))
            if not finals:
                continue
            n = len(finals)
            finals_by[label] = finals
            summary["results"][ds][label] = {
                "n_seeds": n,
                "final_best_mean": float(np.mean(finals)),
                "final_best_std": float(np.std(finals, ddof=1)) if n > 1 else 0.0,
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)) if n > 1 else 0.0,
                "total_wall_clock_sec": float(np.sum(cyc)),
                "mean_cycle_time_sec": float(np.mean(percyc)),
            }
        # serial vs Diff-BBO (the fair head-to-head)
        a = finals_by.get("DALIv2_serial")
        b = finals_by.get("DiffBBO")
        if a and b:
            try:
                U, p = mannwhitneyu(a, b, alternative="two-sided")
                summary["daliv2serial_vs_diffbbo_mannwhitney"][ds] = {
                    "p_two_sided": float(p),
                    "daliv2_serial_mean": float(np.mean(a)),
                    "diffbbo_mean": float(np.mean(b)),
                    "delta": float(np.mean(a) - np.mean(b)),
                }
            except ValueError as e:
                summary["daliv2serial_vs_diffbbo_mannwhitney"][ds] = {"error": str(e)}
    out = os.path.join(outdir, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[summary] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
