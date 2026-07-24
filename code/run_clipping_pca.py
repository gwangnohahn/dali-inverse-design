"""SO clip on/off: log generated condition vectors for the SI PCA panel (Fig S3).

Part A of the clipping SI data task. Runs DALI v2 SO with clipping ON (observed min/max,
0% margin) and OFF (no np.clip), logging every oracle-evaluated (proposed) condition vector
x for PCA. Under clip-ON we also log the pre-clip raw generated condition so the
out-of-range spread can be quantified.

Does NOT modify run_dali_v2.py or any existing results. Writes only to results/clipping_pca/.

Per proposed point we record one row:
  cycle, x_0..x_d (the EVALUATED condition; for clip-ON this is the clipped/in-range value),
  raw_x_0..raw_x_d (pre-clip generated value; == x for noclip),
  in_bounds (1 if raw within observed min/max else 0), best_value
Files: {clip|noclip}_{dataset}_seed{seed}_conditions.csv  + meta_{dataset}.json (phys range).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.utils.data

from ml.model import FCNN, CondDiffu
from util.data import Dataset
from run_so_experiments import (
    DATASETS, COMMON, objective_value, load_problem, warm_start_indices,
)
from run_dali_v2 import (
    V2, adaptive_pi, greedy_select_v2, train_verifier_ensemble, verifier_predict,
)

device = torch.device("cpu")
PCA_SEEDS = [43, 77, 777, 34, 1004]


def run_logging(ds_cfg, seed, comp_all, perf_all, oracle, trials, do_clip):
    np.random.seed(seed)
    torch.manual_seed(seed)
    direction, weights = ds_cfg["direction"], ds_cfg["weights"]
    n_perf, n_cond = len(ds_cfg["perf_idx"]), len(ds_cfg["cond_idx"])
    obs_lb, obs_ub = comp_all.min(0), comp_all.max(0)   # observed physical range (0% margin)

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
    log = []
    for c in range(trials):
        ptr = ds.x.numpy() * xs + xm
        lb, ub = ptr.min(0), ptr.max(0)
        targets = np.random.uniform(lb, ub, size=(COMMON["num_target_candidates"], n_perf))
        sc = np.array([objective_value(t, direction, weights) for t in targets])
        targets = targets[sc >= np.percentile(sc, adaptive_pi(c, trials))]
        if targets.shape[0] == 0:
            targets = np.random.uniform(lb, ub, size=(10, n_perf))

        raw_list = []   # pre-clip generated
        eval_list = []  # value actually used downstream (clipped if do_clip)
        for cx in targets:
            ct_t = torch.tensor((cx - xm) / xs, dtype=torch.float32).reshape(1, -1)
            for _ in range(COMMON["num_comp_samples"]):
                raw = (diffu.predict(ct_t).numpy()[0] * ys + ym)[0]
                raw_list.append(raw)
                eval_list.append(np.clip(raw, obs_lb, obs_ub) if do_clip else raw)
        raw_arr = np.array(raw_list)
        eval_arr = np.array(eval_list)
        cnorm = (eval_arr - ym) / ys

        ep = verifier_predict(verifiers, torch.tensor(cnorm, dtype=torch.float32, device=device))
        eo = ((ep * xs + xm) * np.asarray(direction, float)) @ np.asarray(weights, float)
        P, U = eo.mean(0), eo.std(0)
        keep = np.argsort(-P)[:max(COMMON["batch_size"],
                                   int(np.ceil(cnorm.shape[0] * V2["verifier_keep_frac"])))]
        sl = greedy_select_v2(cnorm[keep], P[keep], U[keep], COMMON["batch_size"],
                              V2["w_perf"], COMMON["alpha_uncertainty"])
        sel = keep[sl]

        for li in sel:
            cr = eval_arr[li]
            raw = raw_arr[li]
            pp = oracle.predict(cr.reshape(1, -1))[0]
            best = max(best, objective_value(pp, direction, weights))
            in_bounds = int(np.all(raw >= obs_lb) and np.all(raw <= obs_ub))
            r = {"cycle": c + 1}
            for j in range(n_cond):
                r[f"x_{j}"] = float(cr[j])
            for j in range(n_cond):
                r[f"raw_x_{j}"] = float(raw[j])
            r["in_bounds"] = in_bounds
            r["best_value"] = best
            log.append(r)
            ds.x = torch.cat([ds.x, torch.tensor((pp - xm) / xs, dtype=torch.float)], 0)
            ds.y = torch.cat([ds.y, torch.tensor((cr - ym) / ys, dtype=torch.float)], 0)

        loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(50):
            pred.fit(loader, op, lf)
        for _ in range(50):
            diffu.fit(loader, odf)
        train_verifier_ensemble(verifiers, ds.y.to(device), ds.x.to(device), 50)

    return log, obs_lb, obs_ub


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv,power_plant")
    ap.add_argument("--seeds", default=",".join(map(str, PCA_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/clipping_pca")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    os.makedirs(args.outdir, exist_ok=True)

    problems = {ds: load_problem(DATASETS[ds]) for ds in datasets}
    for ds in datasets:
        comp, perf, oracle = problems[ds]
        meta = {"dataset": ds, "obs_min": comp.min(0).tolist(), "obs_max": comp.max(0).tolist(),
                "cond_idx": DATASETS[ds]["cond_idx"]}
        with open(os.path.join(args.outdir, f"meta_{ds}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        for mode, do_clip in [("clip", True), ("noclip", False)]:
            for seed in seeds:
                tag = f"{mode}_{ds}_seed{seed}_conditions"
                out_path = os.path.join(args.outdir, tag + ".csv")
                if os.path.exists(out_path):
                    print(f"[skip] {tag}", flush=True)
                    continue
                print(f"[run ] {tag} ...", flush=True)
                log, _, _ = run_logging(DATASETS[ds], seed, comp, perf, oracle, args.trials, do_clip)
                df = pd.DataFrame(log)
                oob = 1.0 - df["in_bounds"].mean()
                df.to_csv(out_path, index=False)
                print(f"       {len(df)} pts, out-of-bounds(raw)={oob:.3f}, "
                      f"final={df['best_value'].iloc[-1]:.4f}", flush=True)
    print("[done] clipping_pca logging complete", flush=True)


if __name__ == "__main__":
    main()
