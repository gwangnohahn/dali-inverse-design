""" 
Active learning pipeline for inverse design using performance->composition models.

Input (X) = performance features, Output (y) = composition features.

Key rules:
- Candidate filtering in performance (X) space via either weighted-sum or Pareto (NO oracle).
- Batch acquisition is done in composition (y) space using uncertainty/diversity (NO oracle).
- Only the finally selected compositions are evaluated by the oracle (experiment surrogate),
  and then logged & used to update the dataset.
- [NEW] Generated conditions are clipped to physical bounds (Strict 0% Margin).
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

# -------------------------------
# Dataset column indices:
#   X (performance) columns -> inputs (8 dims for Steel Fatigue)
#   y (composition) columns -> outputs (5 dims for Steel Fatigue)
# -------------------------------
IDX_INPUT_VARS = [13, 14, 15, 19, 20, 23, 24, 25]
IDX_OUTPUT_VARS = [16, 17, 18, 21, 22]

# -------------------------------
# Default configuration
# -------------------------------
CONFIG = {
    "initial_train_size": 200,
    "trials": 20,
    "batch_size": 5,                      # final compositions per trial (oracle called only here)
    "num_target_candidates": 1000,         # performance(X) candidates for initial filtering
    "num_comp_samples_per_target": 8,     # composition samples per kept performance candidate
    "alpha_uncertainty": 0.7,             # acquisition score in y-space: alpha*unc + (1-alpha)*div
    
    # [Check] Directions / weights apply ONLY in performance-candidate filtering
    # Matches Steel Fatigue (8 dims)
    "objective_direction": [0, 0, 0, -1, -1, 0, 0, -1],
    "objective_weights":   [0, 0, 0, 1, 1, 0, 0,  1],
    "objective_mode": "pareto",           # "weighted" or "pareto" (used only in X-space filtering)
    "run_seed": 43,
    "oracle_seed": 0,
    "candidate_score_percentile": 80,     # used only in weighted mode
    "knn_k": 2,                           # k for kNN uncertainty in composition space
}

# -------------------------------
# Basic guards / helpers
# -------------------------------
def verify_dataset_mapping(dataset: Dataset):
    """Sanity-check that X=performance, y=composition."""
    assert dataset.x.shape[1] == len(IDX_INPUT_VARS)
    assert dataset.y.shape[1] == len(IDX_OUTPUT_VARS)

def objective_value(perf, direction=None, weights=None):
    """
    Weighted-sum scalar objective in performance space (for logging or weighted filtering).
    direction: +1(max), -1(min), 0(ignore); weights: 0(ignore) or >0(used).
    """
    perf = np.asarray(perf).flatten()
    assert perf.shape[0] == len(IDX_INPUT_VARS), "Objective must use performance (X)."
    if direction is not None:
        perf = perf * np.asarray(direction)
    if weights is not None:
        return float(np.dot(perf, np.asarray(weights)))
    return float(perf.mean())

def get_objective_subset(perf: np.ndarray) -> np.ndarray:
    """
    For Pareto mode in X-space: extract the active objectives (weights != 0),
    and transform directions to a minimization view.
    """
    weights = np.array(CONFIG["objective_weights"])
    direction = np.array(CONFIG["objective_direction"])
    mask = weights != 0
    return perf[mask] * (-direction[mask])

def get_pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    Compute Pareto frontier indices under a minimization view.
    """
    N = points.shape[0]
    is_efficient = np.ones(N, dtype=bool)
    for i in range(N):
        if not is_efficient[i]:
            continue
        dominates_i = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        dominates_i[i] = False
        if np.any(dominates_i):
            is_efficient[i] = False
    return np.where(is_efficient)[0]

def append_train_data(dataset: Dataset, perf_raw, comp_raw, device):
    """Add a new (performance, composition) pair to the training dataset."""
    perf_norm = (perf_raw - dataset.x_mean) / dataset.x_std
    comp_norm = (comp_raw - dataset.y_mean) / dataset.y_std
    dataset.x = torch.cat([dataset.x, torch.tensor(perf_norm, dtype=torch.float32)], dim=0)
    dataset.y = torch.cat([dataset.y, torch.tensor(comp_norm, dtype=torch.float32)], dim=0)
    dataset.data = torch.cat([dataset.x, dataset.y], dim=1)
    dataset.x_cuda = dataset.x.to(device)
    dataset.y_cuda = dataset.y.to(device)

# -------------------------------
# Uncertainty / diversity in composition space
# -------------------------------
def comp_uncertainty_knn(cands_norm: np.ndarray, train_norm: np.ndarray, k: int) -> np.ndarray:
    """Uncertainty proxy on compositions: average distance to k nearest training compositions (in normalized y)."""
    k = min(k, max(1, train_norm.shape[0]))  # guard
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nbrs.fit(train_norm)
    dists, _ = nbrs.kneighbors(cands_norm, return_distance=True)
    return dists.mean(axis=1)  # shape: (num_candidates,)

def greedy_diverse_batch(cands_norm: np.ndarray,
                         unc: np.ndarray,
                         batch_size: int,
                         alpha_uncertainty: float) -> np.ndarray:
    """Greedy max-min selection in y-space using score = alpha*U + (1-alpha)*D."""
    N = cands_norm.shape[0]
    selected = []
    remaining = np.arange(N)

    # Normalize uncertainty to [0,1]
    U = unc.copy()
    if np.nanmax(U) > np.nanmin(U):
        U = (U - np.nanmin(U)) / (np.nanmax(U) - np.nanmin(U))
    else:
        U = np.zeros_like(U)

    def min_dist_to_selected(idx):
        if not selected:
            return 0.0
        v = cands_norm[idx]
        ss = cands_norm[selected]
        d = np.linalg.norm(ss - v, axis=1)
        return float(np.min(d))

    D_cache = np.zeros(N, dtype=float)

    for _ in range(batch_size):
        if not selected:
            D_norm = np.zeros_like(U)
        else:
            for i in remaining:
                D_cache[i] = min_dist_to_selected(i)
            D = D_cache[remaining]
            if np.max(D) > np.min(D):
                D_norm_vec = (D - np.min(D)) / (np.max(D) - np.min(D))
            else:
                D_norm_vec = np.zeros_like(D)
            D_norm = np.zeros_like(U)
            D_norm[remaining] = D_norm_vec

        score = alpha_uncertainty * U + (1.0 - alpha_uncertainty) * D_norm
        best_idx_global = remaining[np.argmax(score[remaining])]
        selected.append(best_idx_global)
        remaining = remaining[remaining != best_idx_global]
        if len(remaining) == 0:
            break

    return np.array(selected, dtype=int)

# -------------------------------
# Main
# -------------------------------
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
                        help="Used only in weighted mode: keep top percentile of performance candidates by weighted score.")
    parser.add_argument("--knn-k", type=int, default=CONFIG["knn_k"])
    parser.add_argument("--objective-mode", type=str, choices=["weighted", "pareto"], default=CONFIG["objective_mode"],
                        help="Filtering mode in performance(X) space.")
    args = parser.parse_args()

    # Apply CLI overrides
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
    CONFIG["objective_mode"] = args.objective_mode

    # Seeding
    run_seed = CONFIG["run_seed"] if CONFIG["run_seed"] is not None else int(time.time())
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    # Determinism
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Input (X)=performance, Output (y)=composition")
    print(f"Initial train size: {CONFIG['initial_train_size']}")
    print(f"Run seed: {run_seed}")
    print(f"Oracle seed: {CONFIG['oracle_seed']}")
    print(f"Filtering mode in X-space: {CONFIG['objective_mode']}")
    if CONFIG["objective_mode"] == "weighted":
        print(f"Weighted cutoff: top {CONFIG['candidate_score_percentile']}% by weighted objective.")
    print("Acquisition in **composition** space: score = alpha*uncertainty_kNN + (1-alpha)*diversity_greedy")
    print("Oracle is used **only after selection** to evaluate chosen compositions.")

    os.makedirs("save_active", exist_ok=True)

    # Load dataset
    if not os.path.exists("dataset/steel_fatigue.xlsx"):
        raise FileNotFoundError("Missing dataset file: dataset/steel_fatigue.xlsx")
    data = np.array(pd.read_excel("dataset/steel_fatigue.xlsx"))
    perf_all = data[:, IDX_INPUT_VARS]
    comp_all = data[:, IDX_OUTPUT_VARS]

    # [NEW] Calculate physical bounds for clipping (0% Margin)
    lb_limit = comp_all.min(axis=0)
    ub_limit = comp_all.max(axis=0)

    # Oracle: composition -> performance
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

    # Initial train split
    num_total = perf_all.shape[0]
    if CONFIG["initial_train_size"] > num_total:
        raise ValueError("initial_train_size exceeds number of available samples.")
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
        torch.tensor(perf_train_norm, dtype=torch.float32),
        torch.tensor(comp_train_norm, dtype=torch.float32),
        x_mean,
        x_std,
        y_mean,
        y_std,
    )
    verify_dataset_mapping(dataset_train)

    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)

    var_stat = {"x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}

    # FCNN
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
        # 1) Performance(X) candidates from current X-range
        perf_train_raw = dataset_train.x.numpy() * x_std + x_mean
        lb = perf_train_raw.min(axis=0)
        ub = perf_train_raw.max(axis=0)
        targets_raw = np.random.uniform(lb, ub, size=(CONFIG["num_target_candidates"], len(IDX_INPUT_VARS)))

        # 2) Filter in X-space
        if CONFIG["objective_mode"] == "weighted":
            scores_tmp = [objective_value(c,
                                          direction=CONFIG["objective_direction"],
                                          weights=CONFIG["objective_weights"]) for c in targets_raw]
            threshold = np.percentile(scores_tmp, CONFIG["candidate_score_percentile"])
            keep_mask = np.array(scores_tmp) >= threshold
            targets_raw = targets_raw[keep_mask]
            print(f"Trial {trial+1}: kept {len(targets_raw)} perf-candidates (weighted cutoff).")
        else:  # pareto
            objs = np.array([get_objective_subset(c) for c in targets_raw])
            if objs.ndim == 1:
                objs = objs.reshape(-1, 1)
            if objs.shape[1] == 0:
                print(f"Trial {trial+1}: no active objectives (weights==0). Skipping Pareto filter.")
            else:
                pareto_idx = get_pareto_frontier(objs)
                targets_raw = targets_raw[pareto_idx]
                print(f"Trial {trial+1}: kept {len(targets_raw)} perf-candidates (Pareto frontier).")

        if targets_raw.shape[0] == 0:
            print("Warning: no performance candidates left after filtering; falling back to random 10.")
            targets_raw = np.random.uniform(lb, ub, size=(min(10, CONFIG["num_target_candidates"]), len(IDX_INPUT_VARS)))

        # 3) For each kept performance target, sample K compositions via diffusion
        all_comps = []
        all_comps_parent = []
        for t_i, cand_x in enumerate(targets_raw):
            cand_norm = ((cand_x - x_mean) / x_std).squeeze()
            x_tensor = torch.tensor(cand_norm, dtype=torch.float32, device=device).unsqueeze(0)
            for _ in range(CONFIG["num_comp_samples_per_target"]):
                with torch.no_grad():
                    comp_norm_t = diffu_model.predict(x_tensor)
                    if isinstance(comp_norm_t, torch.Tensor):
                        comp_norm = comp_norm_t.detach().cpu().numpy()[0]
                    else:
                        comp_norm = np.array(comp_norm_t)[0]
                comp_raw = (comp_norm * y_std + y_mean)[0]
                
                # [NEW] Apply Clipping (0% Margin)
                comp_raw = np.clip(comp_raw, lb_limit, ub_limit)
                
                all_comps.append(comp_raw)
                all_comps_parent.append(t_i)
        all_comps = np.array(all_comps)               # (M, Dy)
        all_comps_parent = np.array(all_comps_parent) # (M,)

        # 4) Uncertainty in y-space
        train_comps_raw = (dataset_train.y.numpy() * y_std + y_mean).reshape(-1, len(IDX_OUTPUT_VARS))
        train_comps_norm = (train_comps_raw - y_mean) / y_std
        comps_norm = (all_comps - y_mean) / y_std
        U = comp_uncertainty_knn(comps_norm, train_comps_norm, k=CONFIG["knn_k"])

        # 5) Greedy diverse batch selection in y-space
        sel_idx = greedy_diverse_batch(
            cands_norm=comps_norm,
            unc=U,
            batch_size=CONFIG["batch_size"],
            alpha_uncertainty=CONFIG["alpha_uncertainty"],
        )

        # 6) "Experiment" with Oracle
        for idx_local in sel_idx:
            comp_raw = all_comps[idx_local]
            parent_i = all_comps_parent[idx_local]
            target_raw = targets_raw[parent_i]

            pred_perf = oracle.predict(comp_raw.reshape(1, -1))[0]
            obj = objective_value(
                pred_perf,
                direction=CONFIG.get("objective_direction"),
                weights=CONFIG.get("objective_weights"),
            )

            append_train_data(dataset_train, pred_perf, comp_raw, device)

            row = {"trial": trial + 1, "candidate_idx": cand_counter}
            for i, v in enumerate(target_raw):
                row[f"target_perf_{i}"] = v
            for i, v in enumerate(comp_raw):
                row[f"suggest_comp_{i}"] = v
            for i, v in enumerate(pred_perf):
                row[f"pred_perf_{i}"] = v
            row["objective_score"] = obj
            row["initial_train_size"] = CONFIG["initial_train_size"]
            row["optimization_target"] = "composition_based_selection"
            row["run_seed"] = run_seed
            row["oracle_seed"] = CONFIG["oracle_seed"]
            log_rows.append(row)
            cand_counter += 1

        # 7) Retrain models
        loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=True)
        for _ in range(50):
            pred_model.fit(loader_train, opt_pred, loss_func)
        for _ in range(50):
            diffu_model.fit(loader_train, opt_diffu)

    # Save logs
    df = pd.DataFrame(log_rows)
    mode_tag = CONFIG["objective_mode"]
    out_csv = f"save_active/active_log_{mode_tag}_mod_sp_3.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved log to {out_csv}")

    if "target_perf_0" in df.columns and "target_perf_1" in df.columns:
        plt.figure()
        scatter = plt.scatter(df["target_perf_0"], df["target_perf_1"], c=df["trial"], cmap="viridis")
        plt.xlabel("target_perf_0"); plt.ylabel("target_perf_1")
        plt.colorbar(scatter, label="trial")
        plt.savefig(f"save_active/targets_by_trial_compSEL_{mode_tag}.png", bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    main()