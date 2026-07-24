#!/usr/bin/env python3
"""
Fig. S8 — Per-cycle wall-clock cost of multi-objective optimization.

Reproducible regeneration from raw per-seed run logs (10 seeds each):
  DALI v2 (MOO) : results/v2_final/moo/DALIv2_<dataset>_seed*.csv
  qNEHVI (MOBO) : results/baselines/qNEHVI_<dataset>_seed*.csv
  NSGA-II       : results/baselines/NSGA2_<dataset>_seed*.csv
Cost column: 'cycle_time_sec' (wall-clock seconds per optimization cycle).
Datasets: NOMC (methane_conv, 3-obj) and SFS (steel_fatigue, 3-obj).

Output: results/analysis/FigS8_MOO_cost.png
"""
import os, glob, csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)

METHODS = [
    ("DALI v2 (MOO)", "results/v2_final/moo/DALIv2_{ds}_seed*.csv", "#1f77b4"),
    ("qNEHVI (MOBO)", "results/baselines/qNEHVI_{ds}_seed*.csv",    "#d62728"),
    ("NSGA-II",       "results/baselines/NSGA2_{ds}_seed*.csv",     "#2ca02c"),
]
PANELS = [("NOMC (3-obj)", "methane_conv"), ("SFS (3-obj)", "steel_fatigue")]

def series(pattern):
    """Return (cycles, mean, sd) of cycle_time_sec aggregated across seeds."""
    per_it = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, pattern)):
        if "points" in f:
            continue
        with open(f) as fh:
            for row in csv.DictReader(fh):
                try:
                    it = int(float(row["iteration"])); t = float(row["cycle_time_sec"])
                except (KeyError, ValueError):
                    continue
                per_it[it].append(t)
    if not per_it:
        return None
    cyc = sorted(per_it)
    mean = np.array([np.mean(per_it[c]) for c in cyc])
    sd   = np.array([np.std(per_it[c])  for c in cyc])
    return np.array(cyc), mean, sd

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
gmax = 0.0
for ax, (title, ds) in zip(axes, PANELS):
    for label, patt, color in METHODS:
        s = series(patt.format(ds=ds))
        if s is None:
            continue
        cyc, mean, sd = s
        ax.plot(cyc, mean, "-o", ms=3.5, lw=1.6, color=color, label=label)
        ax.fill_between(cyc, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        gmax = max(gmax, float((mean + sd).max()))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Optimization cycle", fontsize=10)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.set_xlim(left=1)
# shared y-limit with headroom so the wide qNEHVI ±sd band on SFS is not clipped
axes[0].set_ylim(0, gmax * 1.07)
axes[0].set_ylabel("Wall-clock per cycle (s)", fontsize=10)
axes[0].legend(fontsize=8.5, framealpha=0.9, loc="center left")
fig.suptitle("Per-cycle wall-clock cost of MOO: qNEHVI grows with the campaign, "
             "DALI stays bounded, NSGA-II is near-zero", fontsize=10.5, y=1.02)
fig.tight_layout()
out = os.path.join(OUT, "FigS8_MOO_cost.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved:", out)

# also print the summary numbers used
for title, ds in PANELS:
    print(f"\n[{title}]")
    for label, patt, _ in METHODS:
        s = series(patt.format(ds=ds))
        if s is None:
            print(f"  {label}: (no data)"); continue
        cyc, mean, sd = s
        print(f"  {label:16s} cycle{cyc[0]}={mean[0]:.1f}s -> cycle{cyc[-1]}={mean[-1]:.1f}s "
              f"(mean {mean.mean():.1f}s)")
