# -*- coding: utf-8 -*-
r"""
C3_fig11.py — regenerate Fig. 11 (cross-period evaluation of contemporaneous wind-conditioned estimation) from the
exported data OUTD/C3_fig11_data.csv (written by C3_analyse.py from the corrected m0 replay).
Content follows the manuscript caption (L3717-3720): (a) training, validation and test windows for the four folds;
(b) circular-MAE improvement over the climatology (fold-internal M0 lookup table) in each test period, with a
daily-block bootstrap 95% CI for the main test period.
Outputs: OUTD/C3_fig11.png/.pdf (paper-equivalent, daily-block CI on main only, as in the manuscript) and
         OUTD/C3_fig11_7dayCI.png/.pdf (supplementary: 7-day-block 5000-resample paired CI for every fold; the
         main-fold daily-block interval is superposed for reference).
Style: clean, colourblind-safe (Okabe–Ito derived), no chartjunk.
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUTD = 'local_inputs/P040/C3_m5'
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})
C_TRAIN, C_VAL, C_TEST, C_DOT, C_GREY = "#A6CEE3", "#E69F00", "#0072B2", "#0072B2", "#555555"

rows = list(csv.DictReader(open(os.path.join(OUTD, "C3_fig11_data.csv"), encoding="utf-8-sig")))
order = ["f1", "f2", "f3", "main"]
rows = sorted(rows, key=lambda r: order.index(r["fold"]))
F = lambda r, k: float(r[k])

def style(ax):
    ax.grid(axis="x", color="#DDDDDD", lw=0.6, zorder=0); ax.set_axisbelow(True)

def draw(version):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1.0], wspace=0.62))
    # ---- (a) rolling windows ----
    labels = [r["label"].split(" · ")[0] for r in rows]           # F1, F2, F3, Main
    ypos = list(range(len(rows)))[::-1]                           # F1 on top, Main at the bottom (as in the original)
    for y, r in zip(ypos, rows):
        t0, t1 = F(r, "train_start"), F(r, "train_end") + 1       # end of the last training year
        v0, v1 = F(r, "val_year"), F(r, "val_year") + 1
        s0, s1 = F(r, "test_start_year"), F(r, "test_end_year")
        ax1.barh(y, t1 - t0, left=t0, height=0.62, color=C_TRAIN, edgecolor="white", lw=0.8, zorder=2)
        ax1.barh(y, v1 - v0, left=v0, height=0.62, color=C_VAL, edgecolor="white", lw=0.8, zorder=3)
        ax1.barh(y, s1 - s0, left=s0, height=0.62, color=C_TEST, edgecolor="white", lw=0.8, zorder=4)
    ax1.set_yticks(ypos); ax1.set_yticklabels(labels)
    ax1.set_xlim(2000.5, 2027.0); ax1.set_xticks([2001, 2005, 2010, 2015, 2020, 2026])
    ax1.set_ylim(-0.6, len(rows) - 0.4)
    ax1.set_xlabel("Year"); style(ax1)
    ax1.set_title("(a) Rolling evaluation windows", loc="left", fontweight="bold")
    ax1.legend(handles=[Patch(facecolor=C_TRAIN, label="Training"), Patch(facecolor=C_VAL, label="Validation (λ selection)"),
                        Patch(facecolor=C_TEST, label="Test")], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, handlelength=1.4, columnspacing=1.6)
    # ---- (b) gains ----
    for y, r in zip(ypos, rows):
        g = F(r, "reduction_mwd")
        if version == "paper":
            if r["fold"] == "main":
                lo, hi = F(r, "ci_daily1000_lo"), F(r, "ci_daily1000_hi")
                ax2.plot([lo, hi], [y, y], color="black", lw=1.2, zorder=3, solid_capstyle="butt")
                ax2.plot([lo, lo], [y - 0.12, y + 0.12], color="black", lw=1.0, zorder=3); ax2.plot([hi, hi], [y - 0.12, y + 0.12], color="black", lw=1.0, zorder=3)
            ax2.plot(g, y, "o", ms=6.5, color=C_DOT, zorder=4)
            ax2.annotate(f"+{g:.2f}°", (g, y), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        else:
            lo, hi = F(r, "ci7d5000_lo"), F(r, "ci7d5000_hi")
            ax2.plot([lo, hi], [y, y], color=C_DOT, lw=1.6, zorder=3, solid_capstyle="butt")
            ax2.plot([lo, lo], [y - 0.13, y + 0.13], color=C_DOT, lw=1.0, zorder=3); ax2.plot([hi, hi], [y - 0.13, y + 0.13], color=C_DOT, lw=1.0, zorder=3)
            ax2.plot(g, y, "o", ms=6.5, color=C_DOT, zorder=4)
            if r["fold"] == "main":
                dlo, dhi = F(r, "ci_daily1000_lo"), F(r, "ci_daily1000_hi")
                ax2.plot([dlo, dhi], [y - 0.24, y - 0.24], color=C_GREY, lw=1.6, zorder=3)
                ax2.annotate("daily-block", (dhi, y - 0.24), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7, color=C_GREY)
            ax2.annotate(f"+{g:.2f}° [{lo:.2f}, {hi:.2f}]", (g, y), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax2.set_yticks(ypos); ax2.set_yticklabels([r["label"] for r in rows])
    ax2.set_ylim(-0.6, len(rows) - 0.4); ax2.set_xlim(0, 6.5); ax2.set_xticks(range(0, 7))
    ax2.set_xlabel("Circular MAE reduction (°)"); style(ax2)
    ax2.set_title("(b) Gain over climatology" + ("" if version == "paper" else " with 7-day-block 95% CI"), loc="left", fontweight="bold")
    if version == "paper":
        mm = [r for r in rows if r["fold"] == "main"]
        if mm:
            m = mm[0]
            fig.text(0.5, -0.04, f"Main fold: day-block bootstrap 95% CI [{F(m, 'ci_daily1000_lo'):.2f}, {F(m, 'ci_daily1000_hi'):.2f}]° (1,000 resamples)", ha="center", fontsize=7.5, color="#333333")
    else:
        fig.text(0.5, -0.04, "Bars: paired 7-day-block bootstrap, 5,000 resamples (main-table protocol). Grey: main-fold day-block interval for reference.", ha="center", fontsize=7.5, color="#333333")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.3)
    tag = "" if version == "paper" else "_7dayCI"
    fig.savefig(os.path.join(OUTD, f"C3_fig11{tag}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUTD, f"C3_fig11{tag}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", f"C3_fig11{tag}.png/.pdf")

draw("paper"); draw("7day")
