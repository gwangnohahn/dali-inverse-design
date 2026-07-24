"""Reproduce Fig7 (serial Diff-BBO comparison) from raw diffbbo_comparison data, with
manuscript labels: 'DALI v2' -> 'DALI'.  Panels are real best-so-far curves (B=1 serial,
100 oracle evals); p-values are computed live via Mann-Whitney on the raw final values
(steel 10 seeds, methane/power 5 seeds). The capability table + footer are reproduced as
editorial text. DALI is drawn as the emphasized (blue) method.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

RES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.environ.get("FIG_OUT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "manuscript", "figures", "main")))
os.makedirs(OUT, exist_ok=True)
DB = os.path.join(RES, "diffbbo_comparison")

BLUE, ORANGE = "#1f77b4", "#ff7f0e"
SEEDS = {"steel_fatigue": [43, 77, 777, 34, 1004, 0, 1, 2, 3, 7],
         "methane_conv": [43, 77, 777, 34, 1004],
         "power_plant": [43, 77, 777, 34, 1004]}
DSETS = [("SFS", "steel_fatigue", "Fatigue obj. (a.u.)"),
         ("NOMC", "methane_conv", r"C$_2$ Yield (%)"),
         ("CCPP", "power_plant", "Electrical Power (MW)")]


def traj(method, ds):
    rows = []
    for s in SEEDS[ds]:
        p = os.path.join(DB, f"{method}_{ds}_seed{s}.csv")
        if os.path.exists(p):
            rows.append(pd.read_csv(p).sort_values("iteration")["best_value"].values)
    return np.array(rows)


def verdict(ds):
    a = traj("DALIv2serial", ds)[:, -1]
    b = traj("DiffBBO", ds)[:, -1]
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    if p < 0.05:
        txt = "DALI better" if np.mean(a) > np.mean(b) else "Diff-BBO better"
        col = "#c0392b"
    elif p > 0.5:
        txt, col = "no sig. diff.", "#444444"
    else:
        txt, col = "tie", "#444444"
    pstr = f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    # match original wording: NOMC exact tie reads 'tie'
    if abs(np.mean(a) - np.mean(b)) < 1e-9:
        txt = "tie"
    return f"{txt}  (p = {pstr})", col


def main():
    fig = plt.figure(figsize=(12.46, 8.97), dpi=300)

    # ---- 3 convergence panels ----
    panel_x = [0.075, 0.405, 0.735]
    pw, py, ph = 0.235, 0.555, 0.305
    axes = []
    for j, (short, ds, ylab) in enumerate(DSETS):
        ax = fig.add_axes([panel_x[j], py, pw, ph])
        for method, col, lw, hero in [("DALIv2serial", BLUE, 2.5, True),
                                      ("DiffBBO", ORANGE, 2.0, False)]:
            M = traj(method, ds)
            x = np.arange(1, M.shape[1] + 1)
            mean, std = M.mean(0), M.std(0, ddof=1)
            if hero:
                ax.plot(x, mean, color=col, lw=lw, zorder=10, marker="o", markevery=10,
                        ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
            else:
                ax.plot(x, mean, color=col, lw=lw, zorder=8)
            ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.14, lw=0,
                            zorder=hero + 4)
        ax.set_title(f"({'abc'[j]}) {short}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Experimental iteration (n)", fontsize=10)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=9)
        axes.append(ax)

    # ---- suptitle + legend ----
    fig.text(0.5, 0.965, "Serial single-objective comparison: DALI vs Diff-BBO "
             "(100 oracle evaluations)", ha="center", fontsize=13.5, fontweight="bold")
    lh = [plt.Line2D([], [], color=BLUE, lw=2.5, marker="o", ms=5, markeredgecolor="white",
                     label="DALI (serial)"),
          plt.Line2D([], [], color=ORANGE, lw=2.0, label="Diff-BBO (serial)")]
    fig.legend(handles=lh, loc="upper center", ncol=2, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 0.935))

    # ---- p-value verdict annotations ----
    for j, (short, ds, ylab) in enumerate(DSETS):
        txt, col = verdict(ds)
        fig.text(panel_x[j] + pw / 2, 0.475, txt, ha="center", fontsize=11.5,
                 color=col, fontweight="bold")

    # ---- (d) heading ----
    fig.text(0.04, 0.405, "(d) Capability comparison — Diff-BBO is single-objective & serial "
             "only; DALI extends to batch and multi-objective", ha="left", fontsize=11.5,
             fontweight="bold")

    # ---- capability table ----
    ax_t = fig.add_axes([0.04, 0.085, 0.92, 0.30]); ax_t.axis("off")
    cols = ["Method", "Single-objective", "Batch (B > 1)", "Multi-objective", "Paradigm"]
    rows = [["Diff-BBO", "✓", "✗", "✗", "generative inverse (serial, scalar y)"],
            ["DALI", "✓", "✓", "✓", "generative inverse (unified SO/MOO, serial/batch)"]]
    tbl = ax_t.table(cellText=rows, colLabels=cols, cellLoc="center", loc="upper center",
                     colWidths=[0.13, 0.16, 0.14, 0.16, 0.41])
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2.6)
    HEAD, GREEN, PINK = "#3d5a6c", "#d8ead8", "#f6dada"
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc"); cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor(HEAD); cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            mark = rows[r - 1][c]
            if c == 0:
                cell.get_text().set_fontweight("bold")
            if c in (1, 2, 3):
                cell.set_facecolor(GREEN if mark == "✓" else PINK)
                cell.get_text().set_color("#1e7d32" if mark == "✓" else "#c0392b")
                cell.get_text().set_fontweight("bold")
            if c == 4:
                cell.get_text().set_fontstyle("italic")
                cell.get_text().set_color("#333333")

    # ---- footer ----
    fig.text(0.04, 0.045, "Per-evaluation cost: Diff-BBO ≈ DALI batch (~5.0 vs 4.4 s). "
             "DALI maintains serial competitiveness while uniquely supporting batch and MOO.",
             ha="left", fontsize=9.5, color="#555555")

    out = os.path.join(OUT, "Fig7_diffbbo.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
