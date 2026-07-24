"""Reproduce Fig4 (SO performance) and Fig6 (warm-start sensitivity) from results data,
with manuscript-consistent labels:
   DALI v2 -> 'DALI',  DALI v1 -> 'DALI (base)'.
Style (tab10 palette, DALI hero blue solid, base light-blue dashed, error bands/boxes,
mean+-std over 10 seeds) matched to the original PNGs. Only labels differ; data/stats/colors
follow the originals. Originals are backed up under figures/_label_backup/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.environ.get("FIG_OUT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "manuscript", "figures", "main")))
os.makedirs(OUT, exist_ok=True)
SEEDS = [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7]
B = 5  # batch size -> x axis = cumulative oracle evaluations = iteration * B

DSETS = [("SFS", "steel_fatigue", "Fatigue obj. (a.u.)"),
         ("NOMC", "methane_conv", r"C$_2$ Yield (%)"),
         ("CCPP", "power_plant", "Electrical Power (MW)")]

C = {"DALI": "#1f77b4", "base": "#7fb8df", "BO": "#ff7f0e", "TuRBO": "#9467bd",
     "SAASBO": "#2ca02c", "GA": "#d62728", "Random": "#7f7f7f"}

# (label, dir, filename pattern, color, linestyle, lw, zorder, is_hero)
# DALI is the hero method: heavier line + markers + prominent band + top z-order;
# baselines are de-emphasized (thinner lines, faint bands). Values are unchanged raw data.
METHODS = [
    ("DALI",        f"{RES}/v2_final/so", "DALIv2_{ds}_seed{s}.csv", C["DALI"],  "-",  3.6, 30, True),
    ("DALI (base)", f"{RES}/so_runs",     "DALI_{ds}_seed{s}.csv",   C["base"],  "--", 2.2, 14, False),
    ("BO",          f"{RES}/so_runs",     "BO_{ds}_seed{s}.csv",     C["BO"],    "-",  1.3, 5,  False),
    ("TuRBO",       f"{RES}/baselines",   "TuRBO_{ds}_seed{s}.csv",  C["TuRBO"], "-",  1.3, 5,  False),
    ("SAASBO",      f"{RES}/baselines",   "SAASBO_{ds}_seed{s}.csv", C["SAASBO"],"-",  1.3, 5,  False),
    ("GA",          f"{RES}/baselines",   "GA_{ds}_seed{s}.csv",     C["GA"],    "-",  1.3, 5,  False),
    ("Random",      f"{RES}/so_runs",     "Random_{ds}_seed{s}.csv", C["Random"],"-",  1.3, 4,  False),
]


def load_traj(base, pat, ds):
    """Return (n_seeds, 20) best_value matrix."""
    rows = []
    for s in SEEDS:
        p = os.path.join(base, pat.format(ds=ds, s=s))
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p).sort_values("iteration")
        rows.append(d["best_value"].values)
    return np.array(rows)


def make_fig4():
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.7), dpi=300)
    panel = "abcdef"
    # ---- top row (a-c): convergence curves ----
    for j, (short, ds, ylab) in enumerate(DSETS):
        ax = axes[0, j]
        for (label, base, pat, col, ls, lw, z, hero) in METHODS:
            M = load_traj(base, pat, ds)
            if M.size == 0:
                continue
            x = np.arange(1, M.shape[1] + 1) * B
            mean = M.mean(0)
            std = M.std(0, ddof=1)
            if hero:
                ax.plot(x, mean, color=col, ls=ls, lw=lw, zorder=z, label=label,
                        marker="o", markevery=2, ms=5, markeredgecolor="white", markeredgewidth=0.6)
                ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.22, zorder=z - 1, lw=0)
            else:
                ax.plot(x, mean, color=col, ls=ls, lw=lw, zorder=z, label=label, alpha=0.9)
                ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.06, zorder=z - 1, lw=0)
        ax.set_title(f"({panel[j]}) {short}", fontsize=15, fontweight="bold")
        ax.set_xlabel("Experimental iteration (n)", fontsize=13)
        ax.set_ylabel(ylab, fontsize=13)
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=11.5)
    # ---- bottom row (d-f): final-batch boxplots ----
    for j, (short, ds, ylab) in enumerate(DSETS):
        ax = axes[1, j]
        data, labels, colors = [], [], []
        for (label, base, pat, col, ls, lw, z, hero) in METHODS:
            M = load_traj(base, pat, ds)
            if M.size == 0:
                continue
            data.append(M[:, -1])           # final best per seed
            labels.append(label)
            colors.append(col)
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        medianprops=dict(color="black", lw=1.2))
        for patch, col in zip(bp["boxes"], colors):
            is_hero = (col == C["DALI"])
            patch.set_facecolor(col)
            patch.set_alpha(0.9 if is_hero else 0.4)
            patch.set_edgecolor(C["DALI"] if is_hero else "black")
            patch.set_linewidth(2.0 if is_hero else 0.8)
        ax.set_title(f"({panel[3 + j]}) {short} — final performance distribution",
                     fontsize=12.5, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=13)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=11.5)
        # highlight the DALI (hero) tick: bold blue
        for tick in ax.get_xticklabels():
            if tick.get_text() == "DALI":
                tick.set_color(C["DALI"]); tick.set_fontweight("bold")
        ax.grid(alpha=0.25, lw=0.6, axis="y")
        ax.tick_params(labelsize=11.5)
    # shared legend on top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, fontsize=13,
               frameon=False, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(OUT, "Fig4_SO_performance.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def make_fig6():
    N_LEVELS = [20, 50, 100, 200]
    # (label, key, color, marker, linestyle, hero)
    methods = [
        ("DALI", "DALIv2", C["DALI"], "o", "-", True),
        ("DALI (base)", "DALI", C["base"], "D", "--", False),
        ("BO", "BO", C["BO"], "s", "-", False),
        ("Random", "Random", C["Random"], "^", "-", False),
    ]

    def finals_at(key, ds, n):
        vals = []
        for s in SEEDS:
            if key == "DALIv2":   # v2 hero: v2_quickcheck (n<200) + v2_final/so (n=200)
                p = (f"{RES}/v2_final/so/DALIv2_{ds}_seed{s}.csv" if n == 200
                     else f"{RES}/v2_quickcheck/DALIv2_{ds}_n{n}_seed{s}.csv")
            else:                 # base(v1)/BO/Random: warmstart_sweep (n<200) + so_runs (n=200)
                p = (f"{RES}/so_runs/{key}_{ds}_seed{s}.csv" if n == 200
                     else f"{RES}/warmstart_sweep/{key}_{ds}_n{n}_seed{s}.csv")
            if os.path.exists(p):
                vals.append(float(pd.read_csv(p).sort_values("iteration")["best_value"].iloc[-1]))
        return np.mean(vals), np.std(vals, ddof=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.79, 4.66), dpi=300)
    for j, (short, ds, ylab) in enumerate(DSETS):
        ax = axes[j]
        for (label, key, col, mk, ls, hero) in methods:
            ms = [finals_at(key, ds, n) for n in N_LEVELS]
            mean = [m[0] for m in ms]; std = [m[1] for m in ms]
            # DALI(v2) is the focal hero; thin error bars so std whiskers don't dominate
            ax.errorbar(N_LEVELS, mean, yerr=std, color=col, marker=mk, ls=ls,
                        lw=2.4 if hero else 1.4, ms=7.5 if hero else 5.5,
                        markeredgecolor="white" if hero else col, markeredgewidth=0.6 if hero else 0,
                        elinewidth=1.0 if hero else 0.8, capsize=3, capthick=1.0,
                        label=label, alpha=1.0 if hero else 0.8,
                        zorder=30 if hero else 5)
        ax.set_title(short, fontsize=13, fontweight="bold")
        ax.set_xlabel(r"Warm-start size $N_{init}$", fontsize=11)
        ax.set_ylabel(ylab, fontsize=11)
        ax.set_xticks(N_LEVELS)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=10)
        ax.legend(fontsize=10, loc="lower right" if short != "CCPP" else "best", frameon=True)
    fig.suptitle("Effect of warm-start size on final performance (10 seeds)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(OUT, "Fig6_warmstart.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    make_fig4()
    make_fig6()
