"""Reproduce Fig5 (timing) from results/timing_benchmark with manuscript labels:
   'DALI v2'->'DALI', 'DALI v1'->'DALI (base)'.
(a) per-evaluation cost (barh, NOMC vs CCPP); (b) per-cycle cost growth (BO vs DALI batch).
Data from raw timing CSVs / summary.json; only labels change. DALI rows highlighted (blue band).
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.environ.get("FIG_OUT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "manuscript", "figures", "main")))
os.makedirs(OUT, exist_ok=True)
TB = os.path.join(RES, "timing_benchmark")
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
# dataset palette (NOMC, CCPP) — selectable via env PALETTE for design review
PALETTES = {
    "teal_amber":  ("#4f9d8f", "#dba94e"),   # muted teal + warm amber
    "set2":        ("#66c2a5", "#fc8d62"),   # ColorBrewer Set2 soft green + soft orange
    "slate_rose":  ("#6f8fb0", "#cf9486"),   # slate blue + dusty rose
    "sage_clay":   ("#8aab8d", "#c98f6a"),   # sage green + clay
    "pastel_gg":   ("#8fc6a0", "#dccb74"),   # current pastel green/gold
}
GREEN, YELLOW = PALETTES[os.environ.get("PALETTE", "teal_amber")]

# (internal key, display label)  top -> bottom in the original
ROWS = [
    ("Random", "Random"), ("GA", "GA"), ("TuRBO", "TuRBO"),
    ("DiffBBO_serial", "Diff-BBO"), ("SAASBO", "SAASBO"),
    ("DALIv1_batch", "DALI (base) (batch)"), ("DALIv2_batch", "DALI (batch)"),
    ("BO", "BO"), ("DALIv2_serial", "DALI (serial)"),
]
DALI_ROWS = {"DALI (base) (batch)", "DALI (batch)", "DALI (serial)"}


def main():
    s = json.load(open(os.path.join(TB, "summary.json"), encoding="utf-8"))
    so = s["results"]["SO"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300,
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # ---- (a) per-evaluation cost (barh, log x) ----
    order = ROWS[::-1]  # matplotlib barh: first = bottom
    y = np.arange(len(order))
    h = 0.38
    for k, (key, lab) in enumerate(order):
        if lab in DALI_ROWS:
            axA.axhspan(y[k] - 0.5, y[k] + 0.5, color=BLUE, alpha=0.10, zorder=0)
        if lab == "Diff-BBO":
            axA.axhspan(y[k] - 0.5, y[k] + 0.5, color=ORANGE, alpha=0.10, zorder=0)
    nomc = [so["methane_conv"][k]["per_eval_sec_mean"] for k, _ in order]
    nomc_e = [so["methane_conv"][k]["per_eval_sec_std"] for k, _ in order]
    ccpp = [so["power_plant"][k]["per_eval_sec_mean"] for k, _ in order]
    ccpp_e = [so["power_plant"][k]["per_eval_sec_std"] for k, _ in order]
    axA.barh(y + h / 2, nomc, height=h, xerr=nomc_e, color=GREEN,
             edgecolor="#444444", linewidth=0.5,
             label="methane (NOMC)", error_kw=dict(lw=0.8), zorder=3)
    axA.barh(y - h / 2, ccpp, height=h, xerr=ccpp_e, color=YELLOW,
             edgecolor="#444444", linewidth=0.5,
             label="power_plant (CCPP)", error_kw=dict(lw=0.8), zorder=3)
    axA.set_xscale("log")
    axA.set_yticks(y)
    axA.set_yticklabels([lab for _, lab in order], fontsize=12)
    for tick in axA.get_yticklabels():
        if tick.get_text() in DALI_ROWS:
            tick.set_color(BLUE); tick.set_fontweight("bold")
    axA.set_xlabel("Wall-clock per evaluation (s, log scale)", fontsize=12.5)
    axA.set_title("(a) Per-evaluation computational cost", fontsize=14.5, fontweight="bold")
    axA.set_ylim(-0.6, len(order) - 0.4)
    axA.grid(alpha=0.25, lw=0.6, axis="x", which="both")
    axA.tick_params(labelsize=11.5)
    axA.legend(fontsize=11.5, loc="upper center", bbox_to_anchor=(0.5, -0.14),
               ncol=2, frameon=False)

    # ---- (b) per-cycle cost growth (BO vs DALI batch, NOMC & CCPP) ----
    def cyc_curve(method, ds):
        rows = []
        for f in os.listdir(TB):
            if f.startswith(f"{method}_{ds}_seed") and f.endswith(".csv"):
                d = pd.read_csv(os.path.join(TB, f)).sort_values("cycle")
                rows.append(d["cycle_time_sec"].values)
        L = min(len(r) for r in rows)
        arr = np.array([r[:L] for r in rows])
        return np.arange(1, L + 1), arr.mean(0)

    # same pastel dataset palette as (a): colour = dataset (green/gold),
    # style = method (DALI = solid + markers hero; BO = dashed, no markers)
    series = [("DALIv2_batch", "methane_conv", GREEN, "-", "DALI (batch) — NOMC", True),
              ("DALIv2_batch", "power_plant", YELLOW, "-", "DALI (batch) — CCPP", True),
              ("BO", "methane_conv", GREEN, "--", "BO — NOMC", False),
              ("BO", "power_plant", YELLOW, "--", "BO — CCPP", False)]
    for method, ds, col, ls, lab, hero in series:
        x, yv = cyc_curve(method, ds)
        axB.plot(x, yv, color=col, ls=ls, lw=2.8 if hero else 1.8,
                 marker="o" if hero else None, ms=5 if hero else 0,
                 markeredgecolor="#444444" if hero else col, markeredgewidth=0.6 if hero else 0,
                 label=lab, zorder=10 if hero else 6)
    axB.set_xlabel("Optimization cycle", fontsize=12.5)
    axB.set_ylabel("Wall-clock per cycle (s)", fontsize=12.5)
    axB.set_title("(b) Cost growth over the campaign", fontsize=14.5, fontweight="bold")
    axB.grid(alpha=0.25, lw=0.6)
    axB.tick_params(labelsize=11.5)
    axB.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.14),
               ncol=2, frameon=False)

    fig.tight_layout()
    out = os.path.join(OUT, "Fig5_timing.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
