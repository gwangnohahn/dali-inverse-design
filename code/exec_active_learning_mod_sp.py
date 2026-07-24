"""Diffusion-based active learning loop for inverse design.

This script follows the paper's notation where :math:`y` denotes performance inputs
and :math:`x` denotes condition outputs. Historic tensor names remain for backward
compatibility (``dataset.x`` stores normalized performance :math:`y`,
``dataset.y`` stores normalized conditions :math:`x`).

- Candidate filtering keeps the highest-scoring target performances (:math:`y`).
- Acquisition scores uncertainty and diversity in condition space (:math:`x`).
- The oracle evaluates only the finally selected conditions before retraining.
- Generated conditions are clipped to physically plausible bounds.
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBRegressor
import matplotlib.pyplot as plt

from ml.model import FCNN, CondDiffu
from util.data import Dataset

# Indices for dataset columns (code keeps legacy naming for tensors):
#   IDX_INPUT_VARS -> performance targets (:math:`y`, stored in ``dataset.x``)
#   IDX_OUTPUT_VARS -> condition outputs (:math:`x`, stored in ``dataset.y``)
IDX_INPUT_VARS = [13, 14, 15, 19, 20, 23, 24, 25]
IDX_OUTPUT_VARS = [16, 17, 18, 21, 22]

# Default configuration
CONFIG = {
    "initial_train_size": 200,
    "trials": 20,
    "batch_size": 5,
    "num_target_candidates": 200,
    "num_comp_samples_per_target": 8,  # condition samples per kept performance target
    "alpha_uncertainty": 0.7,   # weight for uncertainty vs diversity (on conditions)
    "objective_direction": [0, 0, 0, 0, 0, 0, 0, -1],
    "objective_weights":   [0, 0, 0, 0, 0, 0, 0, 1],
    "run_seed": 43,
    "oracle_seed": 0,
    "candidate_score_percentile": 80,  # keep top X-percentile of target performance scores
    "knn_k": 5,                        # k for kNN uncertainty in condition space
}

def verify_dataset_mapping(dataset: Dataset):
    """
    Validate that stored tensors match :math:`y` (performance) and :math:`x` (condition) counts.

    [NOTE: Inverse Design Mapping]
    Since this is an Inverse Design model (Target Performance -> Required Conditions),
    standard ML tensor notations (dataset.x, dataset.y) are mapped inversely to physical variables:
      - dataset.x (Model Input)  stores Physical y (Performance Targets)
      - dataset.y (Model Label)  stores Physical x (Operating Conditions)
    """
    assert dataset.x.shape[1] == len(IDX_INPUT_VARS)
    assert dataset.y.shape[1] == len(IDX_OUTPUT_VARS)

def objective_value(perf, direction=None, weights=None):
    """Scalarize performance vectors :math:`y` using optional directions and weights."""
    perf = np.asarray(perf).flatten()
    assert perf.shape[0] == len(IDX_INPUT_VARS), "Objective must use performance (y)"
    if direction is not None:
        perf = perf * np.asarray(direction)
    if weights is not None:
        return float(np.dot(perf, np.asarray(weights)))
    return float(perf.mean())

def append_train_data(dataset: Dataset, perf_raw, comp_raw, device):
    """Append one measured performance vector :math:`y` and condition vector :math:`x`."""
    perf_norm = (perf_raw - dataset.x_mean) / dataset.x_std
    comp_norm = (comp_raw - dataset.y_mean) / dataset.y_std
    dataset.x = torch.cat([dataset.x, torch.tensor(perf_norm, dtype=torch.float)], dim=0)
    dataset.y = torch.cat([dataset.y, torch.tensor(comp_norm, dtype=torch.float)], dim=0)
    dataset.data = torch.cat([dataset.x, dataset.y], dim=1)
    dataset.x_cuda = dataset.x.to(device)
    dataset.y_cuda = dataset.y.to(device)

def comp_uncertainty_knn(cands_norm: np.ndarray, train_norm: np.ndarray, k: int) -> np.ndarray:
    """Estimate condition-space uncertainty via k-nearest neighbours."""
    k = min(k, max(1, train_norm.shape[0]))  # guard
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nbrs.fit(train_norm)
    dists, _ = nbrs.kneighbors(cands_norm, return_distance=True)
    return dists.mean(axis=1)  # shape: (num_candidates,)

def greedy_diverse_batch(cands_norm: np.ndarray,
                         unc: np.ndarray,
                         batch_size: int,
                         alpha_uncertainty: float) -> np.ndarray:
    """Select a batch in normalized :math:`x` (condition) space via max-min scoring."""
    N = cands_norm.shape[0]
    selected = []
    remaining = np.arange(N)

    # Normalize uncertainty
    U = unc.copy()
    if np.nanmax(U) > np.nanmin(U):
        U = (U - np.nanmin(U)) / (np.nanmax(U) - np.nanmin(U))
    else:
        U = np.zeros_like(U)

    # Precompute pairwise distances for diversity (optional optimization)
    # Here compute lazily to save memory if N is big
    def min_dist_to_selected(idx):
        if not selected:
            return 0.0
        v = cands_norm[idx]
        ss = cands_norm[selected]
        d = np.linalg.norm(ss - v, axis=1)
        return float(np.min(d))

    D_cache = np.zeros(N, dtype=float)

    for t in range(batch_size):
        # Update D for remaining based on current selected set
        if not selected:
            # First pick: rely on U only
            D_norm = np.zeros_like(U)
        else:
            for i in remaining:
                D_cache[i] = min_dist_to_selected(i)
            # Normalize D on remaining
            D = D_cache[remaining]
            if np.max(D) > np.min(D):
                D_norm_vec = (D - np.min(D)) / (np.max(D) - np.min(D))
            else:
                D_norm_vec = np.zeros_like(D)
            D_norm = np.zeros_like(U)
            D_norm[remaining] = D_norm_vec

        # Combined score
        score = alpha_uncertainty * U + (1.0 - alpha_uncertainty) * D_norm

        # pick best among remaining
        best_idx_global = remaining[np.argmax(score[remaining])]
        selected.append(best_idx_global)
        remaining = remaining[remaining != best_idx_global]

        if len(remaining) == 0:
            break

    return np.array(selected, dtype=int)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-train-size", type=int, default=CONFIG["initial_train_size"])
    parser.add_argument("--run-seed", type=int, default=CONFIG["run_seed"])
    parser.add_argument("--oracle-seed", type=int, default=CONFIG["oracle_seed"])
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-target-candidates", type=int, default=None)
    parser.add_argument("--num-comp-samples", type=int, default=None)
    parser.add_argument("--candidate-score-percentile", type=float, default=CONFIG["candidate_score_percentile"],
                        help="Keep only candidates above this percentile of target performance score")
    parser.add_argument("--knn-k", type=int, default=CONFIG["knn_k"])
    args = parser.parse_args()

    CONFIG["initial_train_size"] = args.initial_train_size
    if args.trials is not None:
        CONFIG["trials"] = args.trials
    if args.batch_size is not None:
        CONFIG["batch_size"] = args.batch_size
    if args.num_target_candidates is not None:
        CONFIG["num_target_candidates"] = args.num_target_candidates
    if args.num_comp_samples is not None:
        CONFIG["num_comp_samples_per_target"] = args.num_comp_samples
    CONFIG["run_seed"] = args.run_seed
    CONFIG["oracle_seed"] = args.oracle_seed
    CONFIG["candidate_score_percentile"] = args.candidate_score_percentile
    CONFIG["knn_k"] = args.knn_k

    run_seed = CONFIG["run_seed"] if CONFIG["run_seed"] is not None else int(time.time())
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Input (y)=performance, Output (x)=conditions")
    print(f"Initial train size: {CONFIG['initial_train_size']}")
    print(f"Run seed: {run_seed}")
    print(f"Oracle seed: {CONFIG['oracle_seed']}")
    print(f"Candidate score percentile cutoff: {CONFIG['candidate_score_percentile']}%")
    print(
        "Selection on **conditions**: score = alpha*uncertainty_kNN + (1-alpha)*diversity_greedy; "
        "Oracle used ONLY after selection."
    )

    os.makedirs("save_active", exist_ok=True)

    data = np.array(pd.read_excel("dataset/steel_fatigue.xlsx"))
    perf_all = data[:, IDX_INPUT_VARS]
    comp_all = data[:, IDX_OUTPUT_VARS]

    # Determine physical bounds for clipping 
    # This prevents the diffusion model from hallucinating extreme outliers.
    lb_limit_raw = comp_all.min(axis=0)
    ub_limit_raw = comp_all.max(axis=0)
    range_width = ub_limit_raw - lb_limit_raw
    margin = range_width * 0 # 0% Margin

    clip_lb = lb_limit_raw - margin
    clip_ub = ub_limit_raw + margin

    # Oracle model: conditions -> performance (used only AFTER selection as experiment surrogate)
    oracle = MultiOutputRegressor(
        XGBRegressor(
            objective="reg:squarederror",
            n_estimators=200,
            max_depth=4,
            random_state=CONFIG["oracle_seed"],
            n_jobs=-1,
            verbosity=0,
        )
    )
    oracle.fit(comp_all, perf_all)

    # Initial training set
    num_total = perf_all.shape[0]
    idx_train = np.random.choice(num_total, CONFIG["initial_train_size"], replace=False)
    perf_train = perf_all[idx_train]
    comp_train = comp_all[idx_train]

    x_mean = perf_train.mean(axis=0, keepdims=True)
    x_std  = perf_train.std(axis=0, keepdims=True) + 1e-8
    y_mean = comp_train.mean(axis=0, keepdims=True)
    y_std  = comp_train.std(axis=0, keepdims=True) + 1e-8

    perf_train_norm = (perf_train - x_mean) / x_std
    comp_train_norm = (comp_train - y_mean) / y_std

    dataset_train = Dataset(
        torch.tensor(perf_train_norm, dtype=torch.float),
        torch.tensor(comp_train_norm, dtype=torch.float),
        x_mean,
        x_std,
        y_mean,
        y_std,
    )
    verify_dataset_mapping(dataset_train)

    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)

    var_stat = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}

    # FCNN predictor for diffusion guidance (performance y -> conditions x)
    pred_model = FCNN(dataset_train.x.shape[1], dataset_train.y.shape[1], dataset_train).to(device)
    opt_pred = torch.optim.AdamW(pred_model.parameters(), lr=5e-4, weight_decay=1e-6)
    loss_func = torch.nn.MSELoss()
    for _ in range(200):
        pred_model.fit(loader_train, opt_pred, loss_func)

    # Conditional diffusion model
    diffu_model = CondDiffu(
        dataset_train.x.shape[1],
        dataset_train.y.shape[1],
        num_steps=200,
        pred_model=pred_model,
        var_stat=var_stat,
    ).to(device)
    opt_diffu = torch.optim.AdamW(diffu_model.parameters(), lr=5e-4, weight_decay=5e-6)
    for _ in range(200):
        diffu_model.fit(loader_train, opt_diffu)

    log_rows = []
    cand_counter = 1

    for trial in range(CONFIG["trials"]):
        # 1) Target performance candidate sampling (search region from current train y)
        perf_train_raw = dataset_train.x.numpy() * x_std + x_mean
        lb = perf_train_raw.min(axis=0)
        ub = perf_train_raw.max(axis=0)
        targets_raw = np.random.uniform(lb, ub, size=(CONFIG["num_target_candidates"], len(IDX_INPUT_VARS)))

        # 2) Keep only top percentile by weighted-sum of target performance (NO oracle)
        scores_tmp = [objective_value(c,
                                      direction=CONFIG["objective_direction"],
                                      weights=CONFIG["objective_weights"]) for c in targets_raw]
        threshold = np.percentile(scores_tmp, CONFIG["candidate_score_percentile"])
        keep_mask = np.array(scores_tmp) >= threshold
        targets_raw = targets_raw[keep_mask]
        target_scores = np.array(scores_tmp)[keep_mask]
        print(f"Trial {trial+1}: kept {len(targets_raw)} target-perf candidates after percentile cutoff")

        # 3) For each kept target, sample conditions with diffusion
        all_comps = []          # list of conditions (raw)
        all_comps_parent = []   # index of parent target
        for t_i, cand_x in enumerate(targets_raw):
            cand_norm = (cand_x - x_mean) / x_std
            cand_tensor = torch.tensor(cand_norm, dtype=torch.float32).reshape(1, -1)

            for _ in range(CONFIG["num_comp_samples_per_target"]):
                comp_norm = diffu_model.predict(cand_tensor).numpy()[0]
                comp_raw = (comp_norm * y_std + y_mean)[0]
                
                # Apply Relaxed Clipping
                comp_raw = np.clip(comp_raw, clip_lb, clip_ub)
                
                all_comps.append(comp_raw)
                all_comps_parent.append(t_i)
        all_comps = np.array(all_comps)                               # shape: (M, dx)
        all_comps_parent = np.array(all_comps_parent)                 # shape: (M,)
        M = all_comps.shape[0]

        # 4) Compute condition-level uncertainty via kNN distance to current train conditions
        train_comps_raw = (dataset_train.y.numpy() * y_std + y_mean)
        train_comps_raw = train_comps_raw.reshape(-1, train_comps_raw.shape[-1])
        # normalize in condition space before distance
        train_comps_norm = (train_comps_raw - y_mean) / y_std
        comps_norm = (all_comps - y_mean) / y_std
        U = comp_uncertainty_knn(comps_norm, train_comps_norm, k=CONFIG["knn_k"])

        # 5) Greedy diverse batch selection in condition space (NO oracle)
        sel_idx = greedy_diverse_batch(
            cands_norm=comps_norm,
            unc=U,
            batch_size=CONFIG["batch_size"],
            alpha_uncertainty=CONFIG["alpha_uncertainty"],
        )

        # 6) "Experiment": Only AFTER selection, evaluate the chosen conditions with the oracle
        for idx_local in sel_idx:
            comp_raw = all_comps[idx_local]
            parent_i = all_comps_parent[idx_local]
            target_raw = targets_raw[parent_i]

            pred_perf = oracle.predict(comp_raw.reshape(1, -1))[0]  # experiment surrogate
            obj = objective_value(
                pred_perf,
                direction=CONFIG.get("objective_direction"),
                weights=CONFIG.get("objective_weights"),
            )

            # update dataset with "measured" (oracle) performance + chosen condition
            append_train_data(dataset_train, pred_perf, comp_raw, device)

            # log
            row = {"trial": trial + 1, "candidate_idx": cand_counter}
            # parent target (for reference)
            for i, v in enumerate(target_raw):
                row[f"target_perf_{i}"] = v
            # chosen condition
            for i, v in enumerate(comp_raw):
                row[f"suggest_comp_{i}"] = v
            # oracle-measured performance (post-selection)
            for i, v in enumerate(pred_perf):
                row[f"pred_perf_{i}"] = v
            row["objective_score"] = obj
            row["initial_train_size"] = CONFIG["initial_train_size"]
            row["optimization_target"] = "composition_based_selection"
            row["run_seed"] = run_seed
            row["oracle_seed"] = CONFIG["oracle_seed"]
            log_rows.append(row)
            cand_counter += 1

        # 7) Retrain models after adding the new batch
        loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
        for _ in range(50):
            pred_model.fit(loader_train, opt_pred, loss_func)
        for _ in range(50):
            diffu_model.fit(loader_train, opt_diffu)

    # Save logs
    df = pd.DataFrame(log_rows)
    out_csv = "save_active/active_log_sp_mod_3.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved log to {out_csv}")

    # quick scatter of first two target perf dims (optional)
    if "target_perf_0" in df and "target_perf_1" in df:
        plt.figure()
        scatter = plt.scatter(df["target_perf_0"], df["target_perf_1"], c=df["trial"], cmap="viridis")
        plt.xlabel("target_perf_0"); plt.ylabel("target_perf_1")
        plt.colorbar(scatter, label="trial")
        plt.savefig("save_active/targets_by_trial_compSEL.png", bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    main()