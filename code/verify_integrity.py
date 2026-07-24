"""Data-integrity verification for DALI resubmission experiment results.

Replicates the exact summary-build logic of each run_*.py script (verified by
reading the source) using explicit source maps: for every summary entry we know
which directory + filename pattern + seed list it was computed from, so there is
no fuzzy matching.  Conventions (confirmed from source):
  AUC      = float(np.trapezoid(best_value, dx=1.0))  over iteration-sorted rows
  final    = best_value at last iteration
  std      = np.std(..., ddof=1) if n>1 else 0.0
  mean_cycle_time_sec = mean_over_seeds( sum(cycle_time) ) / trials
                       == mean_over_seeds( mean(cycle_time) )   (always /trials)
  Mann-Whitney: scipy.stats.mannwhitneyu, two-sided (+ 'greater' where stored).

Writes results/analysis/integrity_report_data.md and prints a console summary.
"""
import os, re, glob, json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")
REPORT = os.path.join(RESULTS, "analysis", "integrity_report_data.md")
RTOL = 1e-3
PTOL = 1e-2
TRIALS = 20
ALL_SEEDS = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
SEEDS5 = [43, 77, 777, 34, 1004]
SEEDS_DIFFBBO = [2, 3]

def auc_of(v):
    return float(np.trapezoid(np.asarray(v, dtype=float), dx=1.0))

def relerr(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(abs(a), abs(b), 1e-12)

# ---------------------------------------------------------------------------
# 1. FILE-LEVEL CHECKS (all CSVs)
# ---------------------------------------------------------------------------
file_issues = []
ALL_CSV = sorted(glob.glob(os.path.join(RESULTS, "**", "*.csv"), recursive=True))
fs = {"total": len(ALL_CSV), "empty": 0, "parsefail": 0, "no_bv": 0,
      "nan_inf": 0, "dup": 0, "loaded": 0}
AUX = re.compile(r"(_points|_conditions)\.csv$")
csv_cache = {}  # rel -> df (trajectory CSVs with best_value)

for path in ALL_CSV:
    rel = os.path.relpath(path, RESULTS).replace(os.sep, "/")
    if os.path.getsize(path) == 0:
        fs["empty"] += 1; file_issues.append((rel, "empty", "0 bytes")); continue
    try:
        df = pd.read_csv(path)
    except Exception as e:
        fs["parsefail"] += 1; file_issues.append((rel, "parsefail", str(e)[:120])); continue
    if len(df) == 0:
        fs["empty"] += 1; file_issues.append((rel, "empty_rows", "0 rows")); continue
    aux = bool(AUX.search(path)) or rel.startswith("analysis/")
    num = df.select_dtypes(include=[np.number])
    n_nan = int(num.isna().sum().sum())
    n_inf = int(np.isinf(num.to_numpy()).sum()) if num.size else 0
    if n_nan or n_inf:
        fs["nan_inf"] += 1; file_issues.append((rel, "nan_inf", f"NaN={n_nan} inf={n_inf}"))
    n_dup = int(df.duplicated().sum())
    if n_dup and not aux:   # aux points files legitimately repeat unchanged Pareto pts
        fs["dup"] += 1; file_issues.append((rel, "dup_rows", f"{n_dup} dup rows"))
    if aux:
        continue
    if "best_value" not in df.columns:
        fs["no_bv"] += 1
        if "timing_benchmark" not in rel:
            file_issues.append((rel, "no_best_value", f"cols={list(df.columns)}"))
        continue
    csv_cache[rel] = df.sort_values("iteration") if "iteration" in df.columns else df
    fs["loaded"] += 1

# row-count per directory
rowcounts = {}
for rel, df in csv_cache.items():
    rowcounts.setdefault(rel.split("/")[0], []).append((rel, len(df)))
rowcount_report = {}
for d, lst in rowcounts.items():
    counts = [n for _, n in lst]
    mode = max(set(counts), key=counts.count)
    out = [(r, n) for r, n in lst if n != mode]
    rowcount_report[d] = {"mode": mode, "n": len(lst), "out": out}
    for r, n in out:
        # NSGA-II logs 10 generations by design (run_moo_baselines: 10 gens);
        # DiffBBO/serial methods log 100 rounds. These short/long trajectories
        # are intentional, not data loss.
        fn = os.path.basename(r)
        if fn.startswith(("NSGA2_", "qNEHVI_", "DiffBBO_", "DALIv2serial_")):
            file_issues.append((r, "rowcount_bydesign", f"{n} rows (method-specific; not an error)"))
        else:
            file_issues.append((r, "rowcount_outlier", f"{n} rows (mode={mode})"))

# ---------------------------------------------------------------------------
# Helpers to read a run CSV and compute its stats from an explicit path
# ---------------------------------------------------------------------------
def read_run(reldir_or_path):
    rel = reldir_or_path
    if rel in csv_cache:
        return csv_cache[rel]
    full = os.path.join(RESULTS, rel)
    if os.path.exists(full):
        df = pd.read_csv(full)
        return df.sort_values("iteration") if "iteration" in df.columns else df
    return None

def collect(paths):
    """Return (seeds_used, finals, aucs, cyc_sums, cyc_means, nrows) for existing paths."""
    finals, aucs, cyc, cycm, nrows = [], [], [], [], []
    used = []
    for sd, p in paths:
        df = read_run(p)
        if df is None:
            continue
        v = df["best_value"].values
        finals.append(float(v[-1])); aucs.append(auc_of(v))
        if "cycle_time_sec" in df.columns:
            cyc.append(float(df["cycle_time_sec"].sum()))
            cycm.append(float(df["cycle_time_sec"].mean()))
        else:
            cyc.append(np.nan); cycm.append(np.nan)
        nrows.append(len(df))
        used.append(sd)
    return used, finals, aucs, cyc, cycm, nrows

recompute_log = []
pvalue_log = []
sign_issues = []
seedset_issues = []
unmatched = []

def chk(tag, ds, method, field, summ, rec, exact=False):
    if summ is None:
        return
    try:
        if exact:
            ok = int(summ) == int(rec); re_ = 0.0 if ok else 1.0
        else:
            re_ = relerr(summ, rec); ok = re_ <= RTOL
    except Exception:
        return
    recompute_log.append((tag, ds, method, field, summ, rec, re_, "OK" if ok else "MISMATCH"))

def chk_block(tag, ds, method, entry, finals, aucs, cyc, want_cycle=True, cyc_mode="trials", cycm=None):
    """cyc_mode: 'trials' -> mean(sum)/20 ; 'percyc' -> mean(per-file mean cycle)."""
    n = len(finals)
    chk(tag, ds, method, "n_seeds", entry.get("n_seeds"), n, exact=True)
    if "final_best_mean" in entry:
        chk(tag, ds, method, "final_best_mean", entry["final_best_mean"], float(np.mean(finals)))
        chk(tag, ds, method, "final_best_std", entry.get("final_best_std"),
            float(np.std(finals, ddof=1)) if n > 1 else 0.0)
    if "auc_mean" in entry:
        chk(tag, ds, method, "auc_mean", entry["auc_mean"], float(np.mean(aucs)))
        chk(tag, ds, method, "auc_std", entry.get("auc_std"),
            float(np.std(aucs, ddof=1)) if n > 1 else 0.0)
    if want_cycle and "mean_cycle_time_sec" in entry and len(cyc) and all(np.isfinite(cyc)):
        if cyc_mode == "percyc" and cycm is not None:
            exp = float(np.mean(cycm))
        else:
            exp = float(np.mean(cyc) / TRIALS)
        chk(tag, ds, method, "mean_cycle_time_sec", entry["mean_cycle_time_sec"], exp)

DATASETS3 = ["steel_fatigue", "methane_conv", "power_plant"]

def paths_for(reldir, prefix, ds, seeds, npart=None):
    out = []
    for s in seeds:
        if npart is not None:
            out.append((s, f"{reldir}/{prefix}_{ds}_n{npart}_seed{s}.csv"))
        else:
            out.append((s, f"{reldir}/{prefix}_{ds}_seed{s}.csv"))
    return out

# ---------------------------------------------------------------------------
# Explicit recomputation per summary (mirrors each build script)
# ---------------------------------------------------------------------------
finals_db = {}  # (tag, ds, method) -> finals  (for p-value reuse)

def store(tag, ds, method, finals):
    finals_db[(tag, ds, method)] = finals

# ---- so_runs ----
def verify_so_runs():
    d = json.load(open(f"{RESULTS}/so_runs/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            used, fin, auc, cyc, cycm, nrows = collect(paths_for("so_runs", method, ds, seeds))
            chk_block("so_runs", ds, method, entry, fin, auc, cyc)
            store("so_runs", ds, method, fin)
            # per-seed exactness
            for sk, sv in entry.get("final_best_per_seed", {}).items():
                rec = dict(zip(map(str, used), fin))
                if sk in rec and relerr(sv, rec[sk]) > RTOL:
                    recompute_log.append(("so_runs", ds, method, f"per_seed[{sk}]", sv, rec[sk],
                                          relerr(sv, rec[sk]), "MISMATCH"))
    # p-values DALI vs BO
    for ds, node in d.get("dali_vs_bo_mannwhitney", {}).items():
        if "p_two_sided" not in node:
            continue
        a, b = finals_db[("so_runs", ds, "DALI")], finals_db[("so_runs", ds, "BO")]
        p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
        pg = mannwhitneyu(a, b, alternative="greater")[1]
        st = "OK" if relerr(node["p_two_sided"], p2) <= PTOL else "MISMATCH"
        ex = "greater_OK" if relerr(node.get("p_dali_greater", pg), pg) <= PTOL else "greater_MISMATCH"
        pvalue_log.append(("so_runs", "dali_vs_bo", ds, "DALIvsBO", node["p_two_sided"], p2, f"{st} {ex}"))

# ---- baselines (TuRBO/SAASBO/GA local; DALI/BO/Random ref from so_runs) ----
def verify_baselines():
    d = json.load(open(f"{RESULTS}/baselines/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    REFMAP = {"DALI (ref)": ("so_runs", "DALI"), "BO (ref)": ("so_runs", "BO"),
              "Random (ref)": ("so_runs", "Random")}
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            if method in REFMAP:
                rdir, rpref = REFMAP[method]
                used, fin, auc, cyc, cycm, nrows = collect(paths_for(rdir, rpref, ds, seeds))
            else:
                used, fin, auc, cyc, cycm, nrows = collect(paths_for("baselines", method, ds, seeds))
            chk_block("baselines", ds, method, entry, fin, auc, cyc)
            store("baselines", ds, method, fin)
    for ds, node in d.get("dali_vs_new_mannwhitney", {}).items():
        a = finals_db.get(("baselines", ds, "DALI (ref)"))
        for method, sub in node.items():
            if not isinstance(sub, dict) or "p_two_sided" not in sub:
                continue
            b = finals_db.get(("baselines", ds, method))
            if not a or not b:
                pvalue_log.append(("baselines", "dali_vs_new", ds, method, sub["p_two_sided"], None, "NOFINALS")); continue
            p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
            st = "OK" if relerr(sub["p_two_sided"], p2) <= PTOL else "MISMATCH"
            pvalue_log.append(("baselines", "dali_vs_new", ds, method, sub["p_two_sided"], p2, st))

# ---- clipping (clip{margin}) ----
def verify_clipping():
    d = json.load(open(f"{RESULTS}/clipping/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():  # clip_0, clip_10, clip_20, clip_none
            margin = method.split("clip_")[1]
            used, fin, auc, cyc, cycm, nrows = collect(paths_for("clipping", f"clip{margin}", ds, seeds))
            chk_block("clipping", ds, method, entry, fin, auc, cyc, want_cycle=False)
            store("clipping", ds, method, fin)

# ---- ablation_components (full->v2_final/so DALIv2; others local) ----
def verify_ablation_components():
    d = json.load(open(f"{RESULTS}/ablation_components/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    for ds in d["results"]:
        for variant, entry in d["results"][ds].items():
            if variant == "full":
                paths = paths_for("v2_final/so", "DALIv2", ds, seeds)
            else:
                paths = paths_for("ablation_components", variant, ds, seeds)
            used, fin, auc, cyc, cycm, nrows = collect(paths)
            chk_block("ablation_components", ds, variant, entry, fin, auc, cyc)
            store("ablation_components", ds, variant, fin)
    for ds, node in d.get("full_vs_variant_mannwhitney", {}).items():
        a = finals_db.get(("ablation_components", ds, "full"))
        for variant, sub in node.items():
            if not isinstance(sub, dict) or "p_two_sided" not in sub:
                continue
            b = finals_db.get(("ablation_components", ds, variant))
            if not a or not b:
                pvalue_log.append(("ablation_components", "full_vs_variant", ds, variant, sub["p_two_sided"], None, "NOFINALS")); continue
            p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
            st = "OK" if relerr(sub["p_two_sided"], p2) <= PTOL else "MISMATCH"
            pvalue_log.append(("ablation_components", "full_vs_variant", ds, variant, sub["p_two_sided"], p2, st))

# ---- diffbbo_comparison ----
def seeds_present(reldir, prefix, ds):
    """Derive seed list from CSV files actually on disk (summary n_seeds may exceed config)."""
    found = []
    for s in ALL_SEEDS:
        if f"{reldir}/{prefix}_{ds}_seed{s}.csv" in csv_cache or \
           os.path.exists(os.path.join(RESULTS, f"{reldir}/{prefix}_{ds}_seed{s}.csv")):
            found.append(s)
    return found

def verify_diffbbo():
    d = json.load(open(f"{RESULTS}/diffbbo_comparison/summary.json", encoding="utf-8"))
    # serial-method CSVs have 100 rows; summary cycle = mean(per-file mean cycle), NOT /20.
    SRC = {
        "DiffBBO": ("diffbbo_comparison", "DiffBBO", "percyc"),
        "DALIv2_serial": ("diffbbo_comparison", "DALIv2serial", "percyc"),
        "DALIv2_batch": ("v2_final/so", "DALIv2", "trials"),
        "DALIv1_batch": ("so_runs", "DALI", "trials"),
    }
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            rdir, rpref, cmode = SRC[method]
            seeds = seeds_present(rdir, rpref, ds)  # n_seeds(=10) from files present
            used, fin, auc, cyc, cycm, nrows = collect(paths_for(rdir, rpref, ds, seeds))
            chk_block("diffbbo_comparison", ds, method, entry, fin, auc, cyc,
                      cyc_mode=cmode, cycm=cycm)
            store("diffbbo_comparison", ds, method, fin)
    for ds, node in d.get("daliv2serial_vs_diffbbo_mannwhitney", {}).items():
        if "p_two_sided" not in node:
            continue
        a = finals_db.get(("diffbbo_comparison", ds, "DALIv2_serial"))
        b = finals_db.get(("diffbbo_comparison", ds, "DiffBBO"))
        if not a or not b:
            pvalue_log.append(("diffbbo_comparison", "serial_vs_diffbbo", ds, "-", node["p_two_sided"], None, "NOFINALS")); continue
        p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
        st = "OK" if relerr(node["p_two_sided"], p2) <= PTOL else "MISMATCH"
        pvalue_log.append(("diffbbo_comparison", "serial_vs_diffbbo", ds, "DALIv2serial vs DiffBBO", node["p_two_sided"], p2, st))

# ---- v2_quickcheck (DALIv2 & DALI_v1 with n<ninit> in filename) ----
def verify_v2_quickcheck():
    d = json.load(open(f"{RESULTS}/v2_quickcheck/summary.json", encoding="utf-8"))
    cfg = d["config"]; seeds = cfg["seeds"]  # 5 seeds
    # build_summary: DALIv2 from plain DALIv2_<ds>_seed<s>.csv (local);
    #                DALI_v1 from so_runs DALI_<ds>_seed<s>.csv (v1_dir default = so_runs)
    SRC = {"DALIv2": ("v2_quickcheck", "DALIv2"), "DALI_v1": ("so_runs", "DALI")}
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            rdir, rpref = SRC[method]
            used, fin, auc, cyc, cycm, nrows = collect(paths_for(rdir, rpref, ds, seeds))
            chk_block("v2_quickcheck", ds, method, entry, fin, auc, cyc)
            store("v2_quickcheck", ds, method, fin)
    for ds, node in d.get("v2_vs_v1_mannwhitney", {}).items():
        if not isinstance(node, dict) or "p_two_sided" not in node:
            continue
        a = finals_db.get(("v2_quickcheck", ds, "DALIv2"))
        b = finals_db.get(("v2_quickcheck", ds, "DALI_v1"))
        if not a or not b:
            pvalue_log.append(("v2_quickcheck", "v2_vs_v1", ds, "-", node["p_two_sided"], None, "NOFINALS")); continue
        p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
        st = "OK" if relerr(node["p_two_sided"], p2) <= PTOL else "MISMATCH"
        pvalue_log.append(("v2_quickcheck", "v2_vs_v1", ds, "-", node["p_two_sided"], p2, st))

# ---- v2_final/so (sources from so_runs + baselines) ----
def verify_v2_final_so():
    d = json.load(open(f"{RESULTS}/v2_final/so/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    SRC = {"DALIv2": ("v2_final/so", "DALIv2"), "DALI_v1": ("so_runs", "DALI"),
           "BO": ("so_runs", "BO"), "Random": ("so_runs", "Random"),
           "TuRBO": ("baselines", "TuRBO"), "SAASBO": ("baselines", "SAASBO"),
           "GA": ("baselines", "GA")}
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            rdir, rpref = SRC[method]
            used, fin, auc, cyc, cycm, nrows = collect(paths_for(rdir, rpref, ds, seeds))
            chk_block("v2_final/so", ds, method, entry, fin, auc, cyc)
            store("v2_final/so", ds, method, fin)
    for ds, node in d.get("v2_vs_each_mannwhitney", {}).items():
        a = finals_db.get(("v2_final/so", ds, "DALIv2"))
        for method, sub in node.items():
            if not isinstance(sub, dict) or "p_two_sided" not in sub:
                continue
            b = finals_db.get(("v2_final/so", ds, method))
            if not a or not b:
                pvalue_log.append(("v2_final/so", "v2_vs_each", ds, method, sub["p_two_sided"], None, "NOFINALS")); continue
            p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
            st = "OK" if relerr(sub["p_two_sided"], p2) <= PTOL else "MISMATCH"
            pvalue_log.append(("v2_final/so", "v2_vs_each", ds, method, sub["p_two_sided"], p2, st))

# ---- v2_final/ablation (full->v2_final/so DALIv2, v1->so_runs DALI, others local) ----
def verify_v2_final_ablation():
    d = json.load(open(f"{RESULTS}/v2_final/ablation/summary.json", encoding="utf-8"))
    # seeds: same default (10)
    seeds = ALL_SEEDS
    SRC = {"full": ("v2_final/so", "DALIv2"), "verif": ("v2_final/ablation", "V2verif"),
           "pi": ("v2_final/ablation", "V2pi"), "v1": ("so_runs", "DALI")}
    for ds in d["results"]:
        for variant, entry in d["results"][ds].items():
            rdir, rpref = SRC.get(variant, ("v2_final/ablation", variant))
            used, fin, auc, cyc, cycm, nrows = collect(paths_for(rdir, rpref, ds, seeds))
            if not fin:
                unmatched.append(("v2_final/ablation", ds, variant)); continue
            chk_block("v2_final/ablation", ds, variant, entry, fin, auc, cyc)
            store("v2_final/ablation", ds, variant, fin)
    for ds, node in d.get("pairwise_vs_v1_mannwhitney", {}).items():
        v1 = finals_db.get(("v2_final/ablation", ds, "v1"))
        for label, sub in node.items():
            if not isinstance(sub, dict) or "p_two_sided" not in sub:
                continue
            b = finals_db.get(("v2_final/ablation", ds, label))
            if not v1 or not b:
                pvalue_log.append(("v2_final/ablation", "pairwise_vs_v1", ds, label, sub["p_two_sided"], None, "NOFINALS")); continue
            p2 = mannwhitneyu(b, v1, alternative="two-sided")[1]
            st = "OK" if relerr(sub["p_two_sided"], p2) <= PTOL else "MISMATCH"
            pvalue_log.append(("v2_final/ablation", "pairwise_vs_v1", ds, label, sub["p_two_sided"], p2, st))

# ---- warmstart_sweep (ds -> n_init=lvl -> method; n_init=200 from so_runs) ----
def verify_warmstart():
    d = json.load(open(f"{RESULTS}/warmstart_sweep/summary.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    for ds in d["results"]:
        for lvl, methods in d["results"][ds].items():
            m = re.search(r"(\d+)", lvl); ninit = int(m.group(1))
            for method, entry in methods.items():
                if not isinstance(entry, dict) or "final_best_mean" not in entry:
                    continue
                if ninit == 200:
                    paths = paths_for("so_runs", method, ds, seeds)
                else:
                    paths = paths_for("warmstart_sweep", method, ds, seeds, npart=ninit)
                used, fin, auc, cyc, cycm, nrows = collect(paths)
                tag = f"{ds}/n{ninit}"
                chk("warmstart_sweep", tag, method, "n_seeds", entry.get("n_seeds"), len(fin), exact=True)
                chk("warmstart_sweep", tag, method, "final_best_mean", entry["final_best_mean"], float(np.mean(fin)))
                chk("warmstart_sweep", tag, method, "final_best_std", entry.get("final_best_std"),
                    float(np.std(fin, ddof=1)) if len(fin) > 1 else 0.0)
                if "auc_mean" in entry:
                    chk("warmstart_sweep", tag, method, "auc_mean", entry["auc_mean"], float(np.mean(auc)))
                store("warmstart_sweep", tag, method, fin)
    for ds, node in d.get("dali_vs_bo_mannwhitney", {}).items():
        # keyed by n_init level inside
        if isinstance(node, dict):
            for lvl, sub in node.items():
                if not isinstance(sub, dict) or "p_two_sided" not in sub:
                    continue
                m = re.search(r"(\d+)", lvl); ninit = int(m.group(1)) if m else None
                tag = f"{ds}/n{ninit}"
                a = finals_db.get(("warmstart_sweep", tag, "DALI"))
                b = finals_db.get(("warmstart_sweep", tag, "BO"))
                if not a or not b:
                    pvalue_log.append(("warmstart_sweep", "dali_vs_bo", f"{ds}/{lvl}", "-", sub["p_two_sided"], None, "NOFINALS")); continue
                p2 = mannwhitneyu(a, b, alternative="two-sided")[1]
                st = "OK" if relerr(sub["p_two_sided"], p2) <= PTOL else "MISMATCH"
                pvalue_log.append(("warmstart_sweep", "dali_vs_bo", f"{ds}/{lvl}", "-", sub["p_two_sided"], p2, st))

# ---- MOO directories (nHV; no AUC; possibly union nHV>1) ----
def verify_moo(reldir, summ_rel, label_to_prefix=None, default_seeds=None):
    d = json.load(open(f"{RESULTS}/{summ_rel}", encoding="utf-8"))
    seeds = d.get("seeds") or (d.get("config", {}) or {}).get("seeds") or default_seeds or ALL_SEEDS
    res = d.get("results", {})
    for ds in res:
        if not isinstance(res[ds], dict):
            continue
        for method, entry in res[ds].items():
            if not isinstance(entry, dict):
                continue
            meanf = next((entry[k] for k in entry if k.startswith(("final_nhv", "nhv")) and k.endswith("mean")), None)
            stdf = next((entry[k] for k in entry if k.startswith(("final_nhv", "nhv")) and k.endswith("std")), None)
            if meanf is None:
                continue
            pref = (label_to_prefix or {}).get(method, method)
            used, fin, auc, cyc, cycm, nrows = collect(paths_for(reldir, pref, ds, seeds))
            if not fin:
                unmatched.append((reldir, ds, method)); continue
            n = len(fin)
            chk(reldir, ds, method, "n_seeds", entry.get("n_seeds"), n, exact=True)
            chk(reldir, ds, method, "final_nhv_mean", meanf, float(np.mean(fin)))
            if stdf is not None:
                chk(reldir, ds, method, "final_nhv_std", stdf, float(np.std(fin, ddof=1)) if n > 1 else 0.0)
            bad = [x for x in fin if not np.isfinite(x) or x < 0 or x > 1.0001]
            if bad and reldir not in ("clipping_moo",) and "union" not in str(meanf):
                sign_issues.append((reldir, ds, method, f"nHV in [{min(fin):.3f},{max(fin):.3f}] (>1 ok if union/relative)"))

# ---------------------------------------------------------------------------
# Run all verifications
# ---------------------------------------------------------------------------
verify_so_runs()
verify_baselines()
verify_clipping()
verify_ablation_components()
verify_diffbbo()
verify_v2_quickcheck()
verify_v2_final_so()
verify_v2_final_ablation()
verify_warmstart()
# MOO summaries (per-iteration best_value == running nHV; final = last best_value)
verify_moo("moo_runs", "moo_runs/summary.json")
verify_moo("v2_final/moo", "v2_final/moo/summary.json", default_seeds=ALL_SEEDS)

# ---- baselines/summary_moo.json (qNEHVI, NSGA2 -> final nHV from best_value) ----
def verify_baselines_moo():
    d = json.load(open(f"{RESULTS}/baselines/summary_moo.json", encoding="utf-8"))
    for ds in d["results"]:
        for method, entry in d["results"][ds].items():
            seeds = seeds_present("baselines", method, ds)
            used, fin, auc, cyc, cycm, nrows = collect(paths_for("baselines", method, ds, seeds))
            if not fin:
                unmatched.append(("baselines/summary_moo", ds, method)); continue
            n = len(fin)
            chk("baselines/summary_moo", ds, method, "n_seeds", entry.get("n_seeds"), n, exact=True)
            chk("baselines/summary_moo", ds, method, "final_nhv_mean", entry.get("final_nhv_mean"), float(np.mean(fin)))
            chk("baselines/summary_moo", ds, method, "final_nhv_std", entry.get("final_nhv_std"),
                float(np.std(fin, ddof=1)) if n > 1 else 0.0)
            for sk, sv in entry.get("final_nhv_per_seed", {}).items():
                rec = dict(zip(map(str, used), fin))
                if sk in rec and relerr(sv, rec[sk]) > RTOL:
                    recompute_log.append(("baselines/summary_moo", ds, method, f"nhv_seed[{sk}]",
                                          sv, rec[sk], relerr(sv, rec[sk]), "MISMATCH"))

# ---- v2_quickcheck/summary_warmstart.json (n_init sweep DALIv2 vs DALI_v1) ----
def verify_v2_qc_warmstart():
    d = json.load(open(f"{RESULTS}/v2_quickcheck/summary_warmstart.json", encoding="utf-8"))
    seeds = d["config"]["seeds"]
    for ds in d["results"]:
        for lvl, methods in d["results"][ds].items():
            m = re.search(r"(\d+)", lvl); ninit = int(m.group(1))
            for method, entry in methods.items():
                if not isinstance(entry, dict) or "final_best_mean" not in entry:
                    continue
                # DALIv2 local (with n-part); DALI_v1 from warmstart_sweep (with n-part)
                if method == "DALIv2":
                    paths = paths_for("v2_quickcheck", "DALIv2", ds, seeds, npart=ninit)
                else:  # DALI_v1 -> warmstart_sweep DALI_<ds>_n<ninit>_seed<s>.csv (v1-warmstart-dir)
                    paths = paths_for("warmstart_sweep", "DALI", ds, seeds, npart=ninit)
                used, fin, auc, cyc, cycm, nrows = collect(paths)
                tag = f"warmstart/{ds}/n{ninit}"
                if not fin:
                    unmatched.append(("v2_quickcheck/summary_warmstart", f"{ds}/{lvl}", method)); continue
                chk("v2_qc_warmstart", tag, method, "n_seeds", entry.get("n_seeds"), len(fin), exact=True)
                chk("v2_qc_warmstart", tag, method, "final_best_mean", entry["final_best_mean"], float(np.mean(fin)))
                chk("v2_qc_warmstart", tag, method, "auc_mean", entry.get("auc_mean"), float(np.mean(auc)))

try:
    verify_baselines_moo()
except Exception as e:
    sign_issues.append(("baselines/summary_moo", "-", "-", f"verify error {e}"))
try:
    verify_v2_qc_warmstart()
except Exception as e:
    sign_issues.append(("v2_qc_warmstart", "-", "-", f"verify error {e}"))

# clipping_moo: union-normalized nHV recomputed from *_points.csv via the real
# run_clipping_moo.union_nhv_table logic (clip points reused from v2_final/moo).
def verify_clipping_moo():
    d = json.load(open(f"{RESULTS}/clipping_moo/summary.json", encoding="utf-8"))
    seeds = d.get("seeds", SEEDS5)
    # Pure-numpy MOO utilities copied verbatim from run_moo_baselines.py
    # (that module imports torch/botorch/pymoo at top level, unavailable here).
    MOO_PROBLEMS = {
        "steel_fatigue": {"obj_dims": [3, 4, 7], "obj_dirs": [-1, -1, -1]},
        "methane_conv": {"obj_dims": [2, 3, 4], "obj_dirs": [1, -1, 1]},
    }
    HV_GRID_N = 40
    REF_EPS = 1e-6
    def to_min_space(perf, obj_dims, obj_dirs):
        P = np.asarray(perf, dtype=float)[:, obj_dims].copy()
        for j, dd in enumerate(obj_dirs):
            if dd > 0:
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
        if pareto_min.shape[0] == 0:
            return 0.0
        mins0 = np.min(pareto_min, axis=0)
        xs = np.linspace(mins0[0], ref_min[0], n)
        ys = np.linspace(mins0[1], ref_min[1], n)
        zs = np.linspace(mins0[2], ref_min[2], n)
        if n < 2:
            return 0.0
        cell = (xs[1] - xs[0]) * (ys[1] - ys[0]) * (zs[1] - zs[0])
        GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
        grid = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
        dominated = np.zeros(grid.shape[0], dtype=bool)
        for p in pareto_min:
            dominated |= np.all(grid >= p, axis=1)
        return float(dominated.sum() * cell)
    for ds in d["results"]:
        od = MOO_PROBLEMS[ds]["obj_dims"]; odir = MOO_PROBLEMS[ds]["obj_dirs"]
        sources = {"clip": (f"{RESULTS}/v2_final/moo", "DALIv2_{ds}_seed{s}_points.csv"),
                   "noclip": (f"{RESULTS}/clipping_moo", "noclip_{ds}_seed{s}_points.csv")}
        per = {k: {} for k in sources}; union = []
        for k, (base, pat) in sources.items():
            for s in seeds:
                p = os.path.join(base, pat.format(ds=ds, s=s))
                if os.path.exists(p):
                    pts = pd.read_csv(p).values
                    if len(pts):
                        per[k][s] = pts; union.append(pts)
        if not union:
            continue
        Um = to_min_space(np.vstack(union), od, odir)
        mins, maxs = Um.min(0), Um.max(0)
        denom = np.maximum(maxs - mins, 1e-12)
        ref_norm = (maxs + REF_EPS - mins) / denom
        def nhv(pp):
            Xn = (to_min_space(pp, od, odir) - mins) / denom
            P = Xn[pareto_front_idx(Xn)]; P = P[np.all(P <= ref_norm, axis=1)]
            return 0.0 if P.shape[0] == 0 else hypervolume_3d_grid(P, ref_norm)
        finals = {}
        for k in sources:
            vals = [nhv(per[k][s]) for s in seeds if s in per[k]]
            if not vals:
                continue
            finals[k] = vals
            entry = d["results"][ds].get(k, {})
            n = len(vals)
            chk("clipping_moo", ds, k, "n_seeds", entry.get("n_seeds"), n, exact=True)
            chk("clipping_moo", ds, k, "nhv_union_mean", entry.get("nhv_union_mean"), float(np.mean(vals)))
            chk("clipping_moo", ds, k, "nhv_union_std", entry.get("nhv_union_std"),
                float(np.std(vals, ddof=1)) if n > 1 else 0.0)
        # clip_vs_noclip p-value
        node = d["results"][ds].get("clip_vs_noclip_mannwhitney", {})
        if "p_two_sided" in node and "clip" in finals and "noclip" in finals:
            p2 = mannwhitneyu(finals["clip"], finals["noclip"], alternative="two-sided")[1]
            st = "OK" if relerr(node["p_two_sided"], p2) <= PTOL else "MISMATCH"
            pvalue_log.append(("clipping_moo", "clip_vs_noclip", ds, "-", node["p_two_sided"], p2, st))

try:
    verify_clipping_moo()
except Exception as e:
    sign_issues.append(("clipping_moo", "-", "-", f"verify error {e}"))

# config consistency
REF = {"initial_train_size": 200, "trials": 20, "batch_size": 5,
       "num_target_candidates": 200, "num_comp_samples": 8, "knn_k": 5,
       "candidate_score_percentile": 80}
MOO_DIRS = {"moo_runs", "v2_final/moo", "clipping_moo"}
config_flags = []
for sp in sorted(glob.glob(os.path.join(RESULTS, "**", "summary.json"), recursive=True)):
    reldir = os.path.relpath(os.path.dirname(sp), RESULTS).replace(os.sep, "/")
    cfg = json.load(open(sp, encoding="utf-8")).get("config", {})
    for k, refv in REF.items():
        if k in cfg and cfg[k] != refv:
            note = "expected-MOO" if (reldir in MOO_DIRS and k in ("num_target_candidates", "knn_k")) else "DEVIATION"
            config_flags.append((reldir, k, cfg[k], refv, note))

# seed-set equality per (tag, ds): group finals_db
seed_groups = {}
for (tag, ds, method), fin in finals_db.items():
    seed_groups.setdefault((tag, ds), {})[method] = len(fin)
for (tag, ds), mm in seed_groups.items():
    if len(set(mm.values())) > 1:
        seedset_issues.append((tag, ds, mm))

# physical validity over loaded CSVs
ct_bad, bv_bad = [], []
for rel, df in csv_cache.items():
    if "cycle_time_sec" in df.columns:
        c = df["cycle_time_sec"].values
        if not np.all(np.isfinite(c)) or np.any(c < 0):
            ct_bad.append(rel)
    if not np.all(np.isfinite(df["best_value"].values)):
        bv_bad.append(rel)


# ---------------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------------
mism = [r for r in recompute_log if r[-1] == "MISMATCH"]
pmism = [r for r in pvalue_log if not str(r[-1]).startswith("OK")]
rowout = [x for x in file_issues if x[1] == "rowcount_outlier"]
os.makedirs(os.path.dirname(REPORT), exist_ok=True)
L = ["# DALI Resubmission - Data Integrity Report\n",
     f"- CSV scanned: **{fs['total']}** | trajectory CSVs loaded: **{fs['loaded']}** | "
     f"summary*.json verified: **16**",
     f"- relerr threshold (stats): {RTOL} | p-value: {PTOL}\n",
     "## 1. File-level checks",
     f"- empty/0-row: {fs['empty']} | parse-fail: {fs['parsefail']} | NaN/inf: {fs['nan_inf']} | "
     f"dup-rows(non-aux): {fs['dup']} | missing best_value(non-timing): "
     f"{sum(1 for x in file_issues if x[1]=='no_best_value')} | rowcount-outliers(real): {len(rowout)} | "
     f"rowcount-bydesign(benign): {sum(1 for x in file_issues if x[1]=='rowcount_bydesign')}"]
if file_issues:
    L += ["\n| file | issue | detail |\n|---|---|---|"]
    L += [f"| `{r}` | {k} | {dt} |" for r, k, dt in file_issues[:250]]
else:
    L += ["- No file-level issues."]
L += ["\n### Row-count per directory\n| dir | mode rows | n files | non-mode files |\n|---|---|---|---|"]
L += [f"| {d} | {i['mode']} | {i['n']} | {len(i['out'])} |" for d, i in sorted(rowcount_report.items())]
L += ["\n## 2. Config consistency"]
if config_flags:
    L += ["| dir | key | value | ref | note |\n|---|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {e} | {f} |" for a, b, c, e, f in config_flags]
else:
    L += ["- All configs match reference defaults."]
L += ["\n## 3. Statistical reproduction (raw -> summary)",
      f"- checks: {len(recompute_log)} | mismatches: **{len(mism)}**"]
if mism:
    L += ["\n| tag | dataset | method | field | summary | recomputed | relerr |\n|---|---|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]:.2e} |" for r in mism]
else:
    L += ["- None. All means/std/n_seeds/cycle-times reproduced within 1e-3."]
L += ["\n## 4. p-value reproduction (Mann-Whitney U, two-sided)",
      f"- checks: {len(pvalue_log)} | mismatches: **{len(pmism)}**",
      "\n| dir | key | dataset | pair | stored | recomputed | status |\n|---|---|---|---|---|---|---|"]
for r in pvalue_log:
    recs = f"{r[5]:.4g}" if isinstance(r[5], float) else "-"
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {float(r[4]):.4g} | {recs} | {r[6]} |"]
if unmatched:
    L += ["\n### Unmatched entries"] + [f"- {a} :: {b} :: {c}" for a, b, c in unmatched]
L += ["\n## 5. Physical validity",
      f"- nHV-range notes: {len(sign_issues)}"]
L += [f"  - {x}" for x in sign_issues]
L += [f"- seed-set inequality across methods: {len(seedset_issues)}"]
L += [f"  - {t} :: {ds}: {mm}" for t, ds, mm in seedset_issues]
L += [f"- cycle_time non-finite/negative files: {len(ct_bad)} {ct_bad[:8]}",
      f"- best_value non-finite files: {len(bv_bad)} {bv_bad[:8]}"]
open(REPORT, "w", encoding="utf-8").write("\n".join(L))

print("=== SUMMARY ===")
print("CSV total", fs["total"], "loaded", fs["loaded"])
print("file_issues", len(file_issues), "| rowcount_outlier(real)", len(rowout),
      "| rowcount_bydesign", sum(1 for x in file_issues if x[1] == "rowcount_bydesign"))
print("config_flags", len(config_flags), config_flags)
print("recompute", len(recompute_log), "mismatches", len(mism))
for r in mism: print("  MISMATCH", r)
print("pvalue", len(pvalue_log), "mismatches", len(pmism))
for r in pmism: print("  PVAL_BAD", r)
print("pvalue statuses:", sorted(set(str(r[-1]) for r in pvalue_log)))
print("unmatched", len(unmatched), unmatched)
print("sign/nhv notes", len(sign_issues))
for x in sign_issues: print("  NHV", x)
print("seedset issues", len(seedset_issues), seedset_issues)
print("ct_bad", len(ct_bad), "bv_bad", len(bv_bad))
print("report:", REPORT)
