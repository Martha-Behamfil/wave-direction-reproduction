# -*- coding: utf-8 -*-
r"""
C3_fig12.py — regenerate Fig. 12 (monthly circular MAE and seasonal structure) from the exported data
OUTD/C3_fig12_monthly.csv and OUTD/C3_fig12_seasonal.csv (written by C3_analyse.py from the corrected m0 replay, main fold,
variable mwd). Content follows the manuscript caption (L3800-3802): (a) monthly comparison of the mode requiring no
real-time inputs (M0 seasonal prior = fold-internal climatological lookup table) and the wind-conditioned estimation
(M5, m0 lineage); (b) group means for January–March, April–May and June, each pooling samples from the corresponding
months in 2025 and 2026 (July–December 2025 only in the monthly panel, Section 4.3 L2410-2411).
Outputs: OUTD/C3_fig12.png/.pdf and OUTD/C3_fig12_reduction.png/.pdf (supplementary: monthly reduction with the
April value annotated). Style: clean, colourblind-safe, no chartjunk.
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUTD = 'local_inputs/P041/C3_m5'
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})
C_M0, C_M5 = "#7F8C99", "#0072B2"        # grey-blue (M0) vs blue (wind-conditioned): distinguishable under all common CVD types

mon = [r for r in csv.DictReader(open(os.path.join(OUTD, "C3_fig12_monthly.csv"), encoding="utf-8-sig")) if r["var"] == "mwd"]
seas = [r for r in csv.DictReader(open(os.path.join(OUTD, "C3_fig12_seasonal.csv"), encoding="utf-8-sig")) if r["var"] == "mwd"]
months = [f"{i:02d}" for i in range(1, 13)]
names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
def series(lst, key, sname, field="MAE"):
    d = {r[key]: float(r[field]) for r in lst if r["series"] == sname}
    return [d[k] for k in (months if key == "month" else ["Jan–Mar", "Apr–May", "Jun"])]
m0 = series(mon, "month", "M0_seasonal_prior"); m5 = series(mon, "month", "Wind_conditioned_estimate")
g0 = series(seas, "group", "M0_seasonal_prior"); g5 = series(seas, "group", "Wind_conditioned_estimate")

def style(ax, axis="y"):
    ax.grid(axis=axis, color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)

# ---------------- main figure ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.38))
x = np.arange(12)
ax1.plot(x, m0, "--", color=C_M0, lw=1.4, marker="D", ms=4.5, mec="white", mew=0.6, label="M0 seasonal prior (no real-time input)", zorder=3)
ax1.plot(x, m5, "-", color=C_M5, lw=1.6, marker="o", ms=4.8, mec="white", mew=0.6, label="Wind-conditioned estimate (M5, m0 lineage)", zorder=4)
ax1.set_xticks(x); ax1.set_xticklabels(names); ax1.set_xlim(-0.5, 11.5); ax1.set_ylim(0, 55)
ax1.set_ylabel("Circular MAE (°)"); ax1.set_xlabel("Month"); style(ax1)
ax1.set_title("(a) Monthly directional error (mwd)", loc="left", fontweight="bold")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, handlelength=2.2, columnspacing=1.5)
# shade the two years' coverage: Jan–Jun pooled 2025+2026, Jul–Dec 2025 only
ax1.axvspan(-0.5, 5.5, color="#F2F2F2", zorder=0)
ax1.text(2.5, 53, "2025 + 2026", ha="center", va="top", fontsize=7, color="#666666"); ax1.text(8.5, 53, "2025", ha="center", va="top", fontsize=7, color="#666666")

xg = np.arange(3); w = 0.36
b0 = ax2.bar(xg - w / 2, g0, w, color=C_M0, edgecolor="white", lw=0.8, label="M0 seasonal prior", zorder=3)
b5 = ax2.bar(xg + w / 2, g5, w, color=C_M5, edgecolor="white", lw=0.8, label="Wind-conditioned estimate", zorder=3)
for b, v in list(zip(b0, g0)) + list(zip(b5, g5)):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
for i in range(3):
    ax2.text(xg[i], max(g0[i], g5[i]) + 4.2, f"−{g0[i] - g5[i]:.1f}°", ha="center", va="bottom", fontsize=7.5, color="#333333")
ax2.set_xticks(xg); ax2.set_xticklabels(["Jan–Mar", "Apr–May", "Jun"]); ax2.set_ylim(0, 55); ax2.set_ylabel("Circular MAE (°)"); style(ax2)
ax2.set_title("(b) Pooled seasonal groups", loc="left", fontweight="bold")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.5)
fig.text(0.5, -0.215, "Group means pool samples from the same months of 2025 and 2026; labels above bars: reduction (M0 − wind-conditioned).", ha="center", fontsize=7.5, color="#333333")
fig.savefig(os.path.join(OUTD, "C3_fig12.png"), bbox_inches="tight"); fig.savefig(os.path.join(OUTD, "C3_fig12.pdf"), bbox_inches="tight")
plt.close(fig); print("saved C3_fig12.png/.pdf")

# ---------------- supplementary: monthly reduction ----------------
red = [a - b for a, b in zip(m0, m5)]
fig, ax = plt.subplots(figsize=(7.2, 2.4))
cols = [C_M5 if i < 6 else "#9CC7E3" for i in range(12)]
bars = ax.bar(x, red, 0.65, color=cols, edgecolor="white", lw=0.8, zorder=3)
for b, v in zip(bars, red):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_xlim(-0.5, 11.5); ax.set_ylim(0, max(red) * 1.25)
ax.set_ylabel("Reduction (°)"); ax.set_xlabel("Month"); style(ax)
ax.set_title("Monthly circular-MAE reduction from contemporaneous wind (M0 − wind-conditioned, mwd, main fold)", loc="left", fontweight="bold")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_M5), plt.Rectangle((0, 0), 1, 1, color="#9CC7E3")],
          labels=["Jan–Jun (2025 + 2026)", "Jul–Dec (2025 only)"], loc="upper left", frameon=False, fontsize=7.5)
fig.savefig(os.path.join(OUTD, "C3_fig12_reduction.png"), bbox_inches="tight"); fig.savefig(os.path.join(OUTD, "C3_fig12_reduction.pdf"), bbox_inches="tight")
plt.close(fig); print("saved C3_fig12_reduction.png/.pdf")
