# Reproducing the experiments

All commands are run from inside `code/`. Default seeds are
`43, 77, 777, 34, 1004, 0, 1, 2, 3, 7` (10 seeds); default budget is 20 cycles, batch 5.
Each driver writes per-seed CSVs and a `summary.json` under `../results/<name>/`.
Reference summaries are in `../results_summary/` (same relative names).

> Note: the emulator experiments below need `code/dataset/steel_fatigue.xlsx` and
> `code/dataset/methane_conv.xlsx`, which are **not** redistributed in this
> repository — see `code/dataset/README.md` for how to obtain and verify them
> (SHA-256 checksums provided). The synthetic benchmark and the DTLZ2 check
> (revision experiments) run without any dataset files.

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

## Revision experiments (Digital Discovery revision; SI Sections 7-8)

All commands run from inside `code/`. Seeds: 43 77 777 34 1004 0 1 2 3 7.

```bash
# Track A/B/C: standard functions, sparsity-coverage family, constrained problems
python run_synthetic_benchmark.py --track A
python run_synthetic_benchmark.py --track B --methods DALIv2,BO,TuRBO,GA,Random
python run_synthetic_benchmark.py --track C --methods DALIv2,BO,TuRBO,GA,Random

# Local-exploitation (LE) diagnostic + LE-only control (Tracks B and C)
python run_dali_le.py    # Track B (writes ../results/synthetic_benchmark/track_B_LE)
python run_dali_le.py --problems cbranin2,cgm6 \
    --outdir ../results/synthetic_benchmark/track_C_LE

# Warm-start size sensitivity on the constrained problems (repeat for 20/50/100;
# N=200 reuses track_C / track_C_LE above)
python run_synthetic_benchmark.py --track C --methods DALIv2 --warm-n 50 \
    --outdir ../results/synthetic_benchmark/track_C_warm50
python run_dali_le.py --problems cbranin2,cgm6 --methods DALIv2LE --warm-n 50 \
    --outdir ../results/synthetic_benchmark/track_C_LE_warm50

# DTLZ2 (M=3, D=6): DALI vs qNEHVI vs NSGA-II, nHV with Holm-corrected MWU
python run_synthetic_moo_dtlz2.py

# Proposal-coordinate logging on SFS/NOMC/CCPP (density analysis, SI Section 8)
python run_dali_v2_logx.py

# Figures
python make_revision_figs.py     # Fig. 10, Fig. S12-S15
python make_warmstart_fig.py     # Fig. S16
python make_density_fig.py       # Fig. S17
```

Reference raw results are provided under `results_revision/`
(folder-to-figure mapping in `results_revision/README.md`).
