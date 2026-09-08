"""Re-run DALIv2 on the three emulator datasets with PROPOSAL-COORDINATE LOGGING.

Purpose (revision R2-1): the original so_runs/v2 results store only best_value per
cycle; the kNN-density analysis ("does DALI reach rare-but-high-performing
designs?") needs the coordinates of every evaluated proposal. This script re-runs
DALIv2 (30 runs: 3 datasets x 10 seeds) with a recording oracle wrapper.

DESIGN-IDENTICAL: no algorithmic change whatsoever -- run_dali_v2.run_dali_v2 is
called as-is; the only difference is that oracle.predict calls are recorded.
(The runs themselves will not bit-match the originals because torch/numpy RNG
state interleaves differently across library versions/hardware, but the protocol
and hyperparameters are identical; these runs are used ONLY for the density
analysis, never to replace the paper's performance numbers.)

Output: ../results/v2_logx/
  DALIv2_<ds>_seed<seed>.csv            (standard columns, for sanity checks only)
  DALIv2_<ds>_seed<seed>_proposals.csv  (iteration, cond_0..cond_{k-1}, perf_0..)
Usage: python run_dali_v2_logx.py            # all 3 datasets x 10 seeds
       python run_dali_v2_logx.py --datasets methane_conv --seeds 43
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from run_so_experiments import DATASETS, COMMON, DEFAULT_SEEDS, load_problem
from run_dali_v2 import run_dali_v2


class RecordingOracle:
    """Wraps the fitted oracle; records every evaluated condition + prediction."""

    def __init__(self, oracle):
        self._oracle = oracle
        self.log_x = []
        self.log_p = []

    def predict(self, X):
        P = self._oracle.predict(X)
        X2, P2 = np.atleast_2d(X), np.atleast_2d(P)
        for i in range(X2.shape[0]):
            self.log_x.append(np.asarray(X2[i], dtype=float).copy())
            self.log_p.append(np.asarray(P2[i], dtype=float).copy())
        return P


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="steel_fatigue,methane_conv,power_plant")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--trials", type=int, default=COMMON["trials"])
    ap.add_argument("--outdir", default="../results/v2_logx")
    args = ap.parse_args()

    datasets = [d for d in args.datasets.split(",") if d]
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    os.makedirs(args.outdir, exist_ok=True)

    for ds_name in datasets:
        print(f"[load] {ds_name} ...", flush=True)
        comp_all, perf_all, oracle = load_problem(DATASETS[ds_name])
        for seed in seeds:
            tag = f"DALIv2_{ds_name}_seed{seed}"
            out_path = os.path.join(args.outdir, tag + ".csv")
            if os.path.exists(out_path):
                print(f"[skip] {tag} (exists)", flush=True)
                continue
            print(f"[run ] {tag} ...", flush=True)
            rec = RecordingOracle(oracle)
            t0 = time.perf_counter()
            rows = run_dali_v2(ds_name, DATASETS[ds_name], seed,
                               comp_all, perf_all, rec, args.trials)
            wall = time.perf_counter() - t0

            df = pd.DataFrame(rows)
            df.insert(0, "method", "DALIv2")
            df.insert(1, "dataset", ds_name)
            df.insert(2, "seed", seed)
            df.to_csv(out_path, index=False)

            B = COMMON["batch_size"]
            n_cond = len(DATASETS[ds_name]["cond_idx"])
            n_perf = len(DATASETS[ds_name]["perf_idx"])
            prop = pd.DataFrame(
                np.hstack([np.asarray(rec.log_x), np.asarray(rec.log_p)]),
                columns=[f"cond_{j}" for j in range(n_cond)] +
                        [f"perf_{j}" for j in range(n_perf)])
            prop.insert(0, "iteration", np.arange(len(rec.log_x)) // B + 1)
            prop.to_csv(os.path.join(args.outdir, tag + "_proposals.csv"), index=False)
            print(f"       done in {wall:.1f}s ({len(rec.log_x)} proposals logged, "
                  f"final best {rows[-1]['best_value']:.4f})", flush=True)


if __name__ == "__main__":
    main()
