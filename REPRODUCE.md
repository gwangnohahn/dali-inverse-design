# Reproducing the experiments

All commands are run from inside `code/`. Default seeds are
`43, 77, 777, 34, 1004, 0, 1, 2, 3, 7` (10 seeds); default budget is 20 cycles, batch 5.
Each driver writes per-seed CSVs and a `summary.json` under `../results/<name>/`.
Reference summaries are in `../results_summary/` (same relative names).

```bash
cd code
```

## Single-objective (SO)

```bash
# DALI (base), BO, Random — 3 datasets x 10 seeds
python run_so_experiments.py
# Stronger SO baselines: TuRBO, SAASBO, surrogate-GA
python run_new_baselines.py
# DALI (full: verifier ensemble + adaptive pi) + module ablation + MOO
python run_v2_final.py
```

## Warm-start sensitivity

```bash
# N_init in {20, 50, 100, 200}; 200 reuses results/so_runs
python run_warmstart_sweep.py
```

## Diffusion-BBO comparison (serial SO)

```bash
python run_diffbbo.py --datasets steel_fatigue,methane_conv,power_plant
```

## Multi-objective (MOO)

```bash
python run_moo_baselines.py        # qNEHVI, NSGA-II
python run_dali_moo_v2.py          # DALI (full) MOO
python recompute_moo_union.py      # union-normalized nHV table (Fig. 9)
```

## Computational cost / timing

```bash
python run_timing_benchmark.py --phase all
```

## Ablation (component)

```bash
python run_ablation_components.py  # no_diffusion / no_verifier-select / no_perf-filter
```

## Robustness to clipping

```bash
python run_clipping.py             # SO: margins 0, +/-10%, +/-20%, none
python run_clipping_moo.py         # MOO clipping
python run_clipping_pca.py         # PCA of clipped regions
```

## Figures and integrity check

```bash
python make_fig4_fig6.py
python make_fig5.py
python make_fig7.py
python make_fig8.py
python verify_integrity.py         # re-derives reported stats from raw CSVs
```
