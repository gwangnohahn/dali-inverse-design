# DALI: Diffusion-based Active Learning for Inverse Design

DALI is an active-learning framework for sample-efficient black-box optimization of
chemical processes. Instead of fitting a forward surrogate `y = f(x)` and searching the
design space, DALI learns a **conditional generator from performance targets (`y`) to
operating/composition conditions (`x`)** and follows a **generate-then-filter** loop:
sample target performances, generate candidate conditions with a conditional diffusion
model, and select a batch with a verifier/uncertainty/diversity filter.

> Notation: throughout the code and docs, **`y` = performance (input to the generator)**
> and **`x` = conditions (output)**. Some legacy tensor names are reversed; comments follow
> the manuscript convention.

This repository accompanies the manuscript *"Diffusion-based Active Learning for Inverse
Design: A Modular Framework Unifying Single-/Multi-objective and Serial/Batch
Optimization"* (*Digital Discovery*, under revision; Manuscript ID DD-ART-07-2026-000538).

## Repository structure

```
code/
  exec_active_learning_mod_sp.py          # single-objective active-learning loop
  exec_active_learning_pareto_mod_sp.py   # multi-objective (Pareto) variant
  run_*.py                                # paper experiment drivers (see REPRODUCE.md)
  make_fig*.py                            # figure generation (incl. make_figS8_moo_cost.py)
  recompute_moo_union.py                  # union-normalized hypervolume (nHV)
  verify_integrity.py                     # data-integrity checks (raw -> summary)
  ml/model.py                             # CARD-style conditional diffusion + networks
  util/data.py, util/eval.py              # data loaders and evaluation utilities
  dataset/*.xlsx                          # benchmark datasets (see DATA.md)
results_summary/                          # reference summary.json for every experiment
                                          # + data-integrity report
LICENSE  NOTICE  REPRODUCE.md  DATA.md
```

## Installation

Python 3.11+ (tested on 3.13.7).

```bash
git clone https://github.com/<org-or-user>/DALI.git
cd DALI/code
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Quickstart

Run from inside `code/` (scripts use paths relative to it). Single-objective loop:

```bash
python exec_active_learning_mod_sp.py
```

Multi-objective (Pareto) loop:

```bash
python exec_active_learning_pareto_mod_sp.py
```

## Reproducing the paper

All experiment drivers, exact commands, seeds, and expected outputs are documented in
**[REPRODUCE.md](REPRODUCE.md)**. Each `run_*.py` writes per-seed CSVs and a `summary.json`
to `../results/...`; the reference summaries are provided under `results_summary/` for
comparison, and `verify_integrity.py` re-derives the reported statistics from the raw CSVs.

## Revision experiments (synthetic benchmark and diagnostics)

The Digital Discovery revision adds a synthetic benchmark with analytical
ground-truth oracles (SI Sections 7–8 of the revised manuscript). New drivers,
all run from inside `code/`:

```
problems_synthetic.py        # analytical test functions, 3x3 Gaussian-mixture family,
                             # constrained Branin / constrained 6-D landscape, DTLZ2
run_synthetic_benchmark.py   # standard functions, sparsity-coverage family,
                             # constrained problems (--warm-n for the warm-start sweep)
run_dali_le.py               # local-exploitation (LE) diagnostic + LE-only control
run_synthetic_moo_dtlz2.py   # DTLZ2 (M=3, D=6): DALI vs qNEHVI vs NSGA-II
run_dali_v2_logx.py          # proposal-coordinate logging on the emulator datasets
make_revision_figs.py        # Fig. 10 and Fig. S12-S15 from the raw CSVs
make_warmstart_fig.py        # Fig. S16 (warm-start size sensitivity)
make_density_fig.py          # Fig. S17 (proposal-density analysis)
make_cgm6_viz.py             # constrained 6-D landscape visualization
```

Seed-level raw results for every revision experiment are provided under
`results_revision/` (see `results_revision/README.md` for the folder-to-figure map).
The synthetic benchmark requires no external datasets.

## Data

The three benchmark datasets and their original sources/licenses are described in
**[DATA.md](DATA.md)**.

## Citation

```bibtex
@article{dali_inverse_design,
  title   = {Diffusion-based Active Learning for Inverse Design: A Modular Framework
             Unifying Single-/Multi-objective and Serial/Batch Optimization},
  author  = {Ahn, Gwang-Noh and Mottafegh, Amirreza and Jang, Seunghun and Na, Gyoung S.},
  journal = {Digital Discovery},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
