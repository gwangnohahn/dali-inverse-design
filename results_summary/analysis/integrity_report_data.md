# DALI Resubmission - Data Integrity Report

- CSV scanned: **1053** | trajectory CSVs loaded: **860** | summary*.json verified: **16**
- relerr threshold (stats): 0.001 | p-value: 0.01

## 1. File-level checks
- empty/0-row: 0 | parse-fail: 0 | NaN/inf: 0 | dup-rows(non-aux): 0 | missing best_value(non-timing): 0 | rowcount-outliers(real): 0 | rowcount-bydesign(benign): 20

| file | issue | detail |
|---|---|---|
| `baselines/NSGA2_methane_conv_seed0.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed1.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed1004.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed2.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed3.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed34.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed43.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed7.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed77.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_methane_conv_seed777.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed0.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed1.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed1004.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed2.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed3.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed34.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed43.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed7.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed77.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |
| `baselines/NSGA2_steel_fatigue_seed777.csv` | rowcount_bydesign | 10 rows (method-specific; not an error) |

### Row-count per directory
| dir | mode rows | n files | non-mode files |
|---|---|---|---|
| ablation_components | 20 | 60 | 0 |
| baselines | 20 | 130 | 20 |
| clipping | 20 | 120 | 0 |
| clipping_moo | 20 | 10 | 0 |
| diffbbo_comparison | 100 | 40 | 0 |
| moo_runs | 20 | 20 | 0 |
| so_runs | 20 | 90 | 0 |
| v2_final | 20 | 90 | 0 |
| v2_quickcheck | 20 | 30 | 0 |
| warmstart_sweep | 20 | 270 | 0 |

## 2. Config consistency
| dir | key | value | ref | note |
|---|---|---|---|---|
| moo_runs | num_target_candidates | 1000 | 200 | expected-MOO |
| moo_runs | knn_k | 2 | 5 | expected-MOO |

## 3. Statistical reproduction (raw -> summary)
- checks: 693 | mismatches: **4**

| tag | dataset | method | field | summary | recomputed | relerr |
|---|---|---|---|---|---|---|
| diffbbo_comparison | steel_fatigue | DiffBBO | mean_cycle_time_sec | 4.616849837000191 | 4.705292307501251 | 1.88e-02 |
| diffbbo_comparison | steel_fatigue | DALIv2_serial | mean_cycle_time_sec | 30.148995407000765 | 26.499353214899806 | 1.21e-01 |
| diffbbo_comparison | steel_fatigue | DALIv2_batch | mean_cycle_time_sec | 22.114306399998167 | 21.295683010999674 | 3.70e-02 |
| diffbbo_comparison | steel_fatigue | DALIv1_batch | mean_cycle_time_sec | 15.325386294999948 | 15.544943267999992 | 1.41e-02 |

## 4. p-value reproduction (Mann-Whitney U, two-sided)
- checks: 59 | mismatches: **0**

| dir | key | dataset | pair | stored | recomputed | status |
|---|---|---|---|---|---|---|
| so_runs | dali_vs_bo | steel_fatigue | DALIvsBO | 0.4567 | 0.4567 | OK greater_OK |
| so_runs | dali_vs_bo | methane_conv | DALIvsBO | 0.03883 | 0.03883 | OK greater_OK |
| so_runs | dali_vs_bo | power_plant | DALIvsBO | 0.344 | 0.344 | OK greater_OK |
| baselines | dali_vs_new | steel_fatigue | TuRBO | 0.001228 | 0.001228 | OK |
| baselines | dali_vs_new | steel_fatigue | SAASBO | 0.003274 | 0.003274 | OK |
| baselines | dali_vs_new | steel_fatigue | GA | 0.0003873 | 0.0003873 | OK |
| baselines | dali_vs_new | methane_conv | TuRBO | 0.0173 | 0.0173 | OK |
| baselines | dali_vs_new | methane_conv | SAASBO | 0.01029 | 0.01029 | OK |
| baselines | dali_vs_new | methane_conv | GA | 0.08332 | 0.08332 | OK |
| baselines | dali_vs_new | power_plant | TuRBO | 0.02831 | 0.02831 | OK |
| baselines | dali_vs_new | power_plant | SAASBO | 0.08164 | 0.08164 | OK |
| baselines | dali_vs_new | power_plant | GA | 0.005142 | 0.005142 | OK |
| ablation_components | full_vs_variant | methane_conv | no_diffusion | 0.0006603 | 0.0006603 | OK |
| ablation_components | full_vs_variant | methane_conv | no_selection | 0.003747 | 0.003747 | OK |
| ablation_components | full_vs_variant | methane_conv | no_perf_filter | 0.5184 | 0.5184 | OK |
| ablation_components | full_vs_variant | power_plant | no_diffusion | 0.04117 | 0.04117 | OK |
| ablation_components | full_vs_variant | power_plant | no_selection | 0.6495 | 0.6495 | OK |
| ablation_components | full_vs_variant | power_plant | no_perf_filter | 0.9396 | 0.9396 | OK |
| diffbbo_comparison | serial_vs_diffbbo | steel_fatigue | DALIv2serial vs DiffBBO | 0.02771 | 0.02771 | OK |
| v2_quickcheck | v2_vs_v1 | methane_conv | - | 1 | 1 | OK |
| v2_quickcheck | v2_vs_v1 | power_plant | - | 1 | 1 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | DALI_v1 | 0.2769 | 0.2769 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | BO | 0.7573 | 0.7573 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | Random | 0.2235 | 0.2235 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | TuRBO | 0.007175 | 0.007175 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | SAASBO | 0.3373 | 0.3373 | OK |
| v2_final/so | v2_vs_each | steel_fatigue | GA | 0.0006389 | 0.0006389 | OK |
| v2_final/so | v2_vs_each | methane_conv | DALI_v1 | 0.08911 | 0.08911 | OK |
| v2_final/so | v2_vs_each | methane_conv | BO | 0.00197 | 0.00197 | OK |
| v2_final/so | v2_vs_each | methane_conv | Random | 0.0006637 | 0.0006637 | OK |
| v2_final/so | v2_vs_each | methane_conv | TuRBO | 0.0006637 | 0.0006637 | OK |
| v2_final/so | v2_vs_each | methane_conv | SAASBO | 0.5036 | 0.5036 | OK |
| v2_final/so | v2_vs_each | methane_conv | GA | 0.0029 | 0.0029 | OK |
| v2_final/so | v2_vs_each | power_plant | DALI_v1 | 0.5699 | 0.5699 | OK |
| v2_final/so | v2_vs_each | power_plant | BO | 0.5449 | 0.5449 | OK |
| v2_final/so | v2_vs_each | power_plant | Random | 0.3068 | 0.3068 | OK |
| v2_final/so | v2_vs_each | power_plant | TuRBO | 0.04117 | 0.04117 | OK |
| v2_final/so | v2_vs_each | power_plant | SAASBO | 0.2258 | 0.2258 | OK |
| v2_final/so | v2_vs_each | power_plant | GA | 0.004058 | 0.004058 | OK |
| v2_final/ablation | pairwise_vs_v1 | methane_conv | full | 0.08911 | 0.08911 | OK |
| v2_final/ablation | pairwise_vs_v1 | methane_conv | verif | 0.6165 | 0.6165 | OK |
| v2_final/ablation | pairwise_vs_v1 | methane_conv | pi | 0.2325 | 0.2325 | OK |
| v2_final/ablation | pairwise_vs_v1 | power_plant | full | 0.5699 | 0.5699 | OK |
| v2_final/ablation | pairwise_vs_v1 | power_plant | verif | 0.3248 | 0.3248 | OK |
| v2_final/ablation | pairwise_vs_v1 | power_plant | pi | 0.5446 | 0.5446 | OK |
| warmstart_sweep | dali_vs_bo | steel_fatigue/n_init=20 | - | 0.5205 | 0.5205 | OK |
| warmstart_sweep | dali_vs_bo | steel_fatigue/n_init=50 | - | 0.6498 | 0.6498 | OK |
| warmstart_sweep | dali_vs_bo | steel_fatigue/n_init=100 | - | 0.4932 | 0.4932 | OK |
| warmstart_sweep | dali_vs_bo | steel_fatigue/n_init=200 | - | 0.4567 | 0.4567 | OK |
| warmstart_sweep | dali_vs_bo | methane_conv/n_init=20 | - | 0.5959 | 0.5959 | OK |
| warmstart_sweep | dali_vs_bo | methane_conv/n_init=50 | - | 0.09968 | 0.09968 | OK |
| warmstart_sweep | dali_vs_bo | methane_conv/n_init=100 | - | 0.01533 | 0.01533 | OK |
| warmstart_sweep | dali_vs_bo | methane_conv/n_init=200 | - | 0.03883 | 0.03883 | OK |
| warmstart_sweep | dali_vs_bo | power_plant/n_init=20 | - | 0.005795 | 0.005795 | OK |
| warmstart_sweep | dali_vs_bo | power_plant/n_init=50 | - | 0.2123 | 0.2123 | OK |
| warmstart_sweep | dali_vs_bo | power_plant/n_init=100 | - | 0.5966 | 0.5966 | OK |
| warmstart_sweep | dali_vs_bo | power_plant/n_init=200 | - | 0.344 | 0.344 | OK |
| clipping_moo | clip_vs_noclip | steel_fatigue | - | 1 | 1 | OK |
| clipping_moo | clip_vs_noclip | methane_conv | - | 0.09524 | 0.09524 | OK |

## 5. Physical validity
- nHV-range notes: 2
  - ('moo_runs', 'methane_conv', 'DALI', 'nHV in [0.976,1.123] (>1 ok if union/relative)')
  - ('v2_final/moo', 'methane_conv', 'DALIv2', 'nHV in [0.827,1.136] (>1 ok if union/relative)')
- seed-set inequality across methods: 0
- cycle_time non-finite/negative files: 0 []
- best_value non-finite files: 0 []

## 6. Interpretation of the only flagged statistical mismatch

The 4 statistical mismatches are ALL `mean_cycle_time_sec` for diffbbo_comparison
(steel_fatigue only; that summary contains no other dataset). Stored vs recomputed:

| method | stored cyc (s) | recomputed (s) | rel.err |
|---|---|---|---|
| DiffBBO | 4.617 | 4.705 | 1.9% |
| DALIv2_serial | 30.149 | 26.499 | 12.1% |
| DALIv2_batch | 22.114 | 21.296 | 3.7% |
| DALIv1_batch | 15.325 | 15.545 | 1.4% |

Root cause / severity = MINOR (not a data-integrity problem):
- These are wall-clock TIMING values recorded LIVE during the original runs, under
  multi-process CPU contention. Re-deriving them from the current CSV `cycle_time_sec`
  column gives slightly different numbers because the CSVs were (re)written at a
  different contention level. final_best / AUC / std / per-seed / p-values all
  reproduce EXACTLY (relerr < 1e-3).
- The manuscript itself (manuscript/Tables_timing_capability.md, lines 3-5) states
  that so_runs/baselines/diffbbo wall-clock is contention-bound and is NOT used for
  speed claims; the only timing table used in the paper comes from
  results/timing_benchmark/ (single process, fixed threads=4). So these stale
  diffbbo timings feed no manuscript claim.

CONCLUSION: All scientifically reported quantities (final best, AUC, n_seeds,
per-seed values, nHV, union-nHV, and every Mann-Whitney p-value) reproduce from the
raw CSVs within tolerance. No critical or warning-level data-integrity issues.
