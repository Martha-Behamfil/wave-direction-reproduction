"""Render the data-driven figures of the second revision from archived plotting inputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

import figure_data as data
import figure_style as style

LEADS = data.LEADS
BLUE, GREEN, ORANGE, GRAY, PURPLE = style.BLUE, style.GREEN, style.ORANGE, style.GRAY, style.PURPLE
OUTPUT = Path("review_outputs/figures")
DPI = 600


def save(fig, number):
    fig.savefig(OUTPUT / f"Fig{number:02d}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def point_and_bounds(row):
    return [float(row[k]) for k in ("difference_deg", "ci95_low", "ci95_high")]


def paired_panel(ax, rows, labels, title):
    style.style(ax, title, "x")
    ax.axvline(0, color="#444444", lw=1, ls="--")
    for i, row in enumerate(rows):
        point, lo, hi = point_and_bounds(row)
        supported = data.signif(row)
        color = BLUE if point < 0 else ORANGE
        ax.errorbar(point, i, xerr=[[point - lo], [hi - point]], color=color,
                    fmt="D" if supported else "o", mfc=color if supported else "white",
                    lw=1.35, ms=5.5, capsize=3)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.margins(x=0.10)


def figure4():
    point = 137  # The representative grid point identified in the current manuscript.
    with np.load(data.ROOT / "model_assets/scs_preprocessing/m0_table.npz", allow_pickle=False) as m:
        ss, cc = m["m0_s_mwd"][:, :, point], m["m0_c_mwd"][:, :, point]
    angle = np.rad2deg(np.arctan2(ss, cc)) % 360
    annual = np.rad2deg(np.unwrap(np.arctan2(ss.mean(axis=1), cc.mean(axis=1))))
    annual += annual[0] % 360 - annual[0]
    meta = data.ROOT / "model_assets/scs_feature_source/models/grid_meta.npz"
    with np.load(meta, allow_pickle=False) as grid:
        days, hours = grid["doy_bins"], grid["hour_bins"]
    assert angle.shape == (len(days), len(hours))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.5), width_ratios=(1, 1.28))
    im = a.pcolormesh(days, hours, angle.T, cmap="twilight", vmin=0, vmax=360, shading="nearest")
    a.set_title("(a) Circular climatology lookup", pad=11)
    a.set(xlabel="Day of year", ylabel="Hour (UTC)",
          ylim=(0, 24), yticks=(0, 6, 12, 18, 24))
    a.set_xticks((15, 105, 196, 288), ("Jan", "Apr", "Jul", "Oct"))
    cb = fig.colorbar(im, ax=a, fraction=0.048, pad=0.045, ticks=(0, 90, 180, 270, 360))
    cb.set_label("Wave-from direction (°)")
    for i, h in enumerate((0, 3, 6, 9)):
        j = np.argmin(abs(hours - h))
        line = np.rad2deg(np.unwrap(np.arctan2(ss[:, j], cc[:, j])))
        line += 360 * round((annual[0] - line[0]) / 360)
        b.plot(days, line, color=BLUE, alpha=0.22, lw=1.25,
               label="Individual hours" if i == 0 else None)
    b.plot(days, annual, color=BLUE, lw=2.8, label="Circular daily mean")
    style.style(b, "(b) Annual direction cycle")
    b.set(xlabel="Day of year",
          ylabel="Wave direction (unwrapped, °)", xlim=(0, 365.25))
    b.set_xticks((15, 75, 136, 196, 258, 319), ("Jan", "Mar", "May", "Jul", "Sep", "Nov"))
    b.legend(loc="best", frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.88, wspace=0.48)
    fig.text(0.53, 0.035, "Example: ocean grid point 137", ha="center", color=GRAY)
    save(fig, 4)


def figure8():
    arches = [name for _, name in style.ARCHES]
    refs = ("persistence", "AR(24), lags 0–23")
    values, stars = [], []
    for lead in LEADS:
        compare = data.sr if lead < 120 else data.ls
        values.append([float(compare(lead, a)["difference_deg"]) for a in arches]
                      + [float(data.cl(lead, r)["difference_deg"]) for r in refs])
        stars.append([all(data.signif(compare(lead, a, days)) for days in (7, 14, 28))
                      for a in arches] + [False, False])
    values = np.asarray(values)
    assert values.shape == (14, 12)
    fig, ax = plt.subplots(figsize=(11.5, 7.8))
    im = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        decimals = 3 if 0 < abs(value) < 0.005 else 2
        label = f"{value:.{decimals}f}" + ("*" if stars[i][j] else "")
        ax.text(j, i, label, ha="center", va="center", fontsize=13,
                color="white" if abs(value) > 1.8 else "#111111")
    ax.set_xticks(range(12), arches + ["Persistence", "AR(24)"],
                  rotation=28, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(14), style.lead_labels(LEADS))
    ax.set_ylabel("Lead time")
    ax.set_title("Full-window circular MAE difference: proposed minus baseline",
                 fontsize=17, pad=12)
    for edge in (6.5, 12.5):
        ax.axhline(edge, color="#333333", lw=1)
    ax.axvline(9.5, color="#333333", lw=1)
    ax.tick_params(axis="both", length=0, labelsize=13)
    cb = fig.colorbar(im, ax=ax, shrink=0.76, pad=0.025, fraction=0.035, extend="both", ticks=range(-3, 4))
    cb.set_label("Circular MAE difference (°)", fontsize=14)
    fig.subplots_adjust(left=0.085, right=0.93, bottom=0.17, top=0.93)
    save(fig, 8)


def figure9():
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.4))
    labels = style.lead_labels(data.LONG)
    titles = ("(a) Relative to climatology M0",
              "(b) Relative to seasonal correction only")
    for ax, ref, title in zip(axes, ("m0", "season3"), titles):
        paired_panel(ax, [data.cr(lead, ref) for lead in data.LONG], labels, title)
        ax.set(xlabel="Proposed minus reference circular MAE (°)", xlim=(-0.43, 0.14))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.17, top=0.88, wspace=0.30)
    save(fig, 9)


def figure10():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for lead, fmt, color in zip((6, 24, 72), ("o-", "s--", "^-."), (BLUE, GREEN, ORANGE)):
        triplets = np.array([(0, 0, 0)] + [point_and_bounds(data.wc(lead, s)) for s in (1, 2, 3)])
        means, lo, hi = triplets.T
        axes[0].errorbar(range(4), means, yerr=[means-lo, hi-means], fmt=fmt, color=color, capsize=4, ms=6,
                         label=f"{lead} h")
    m5_increases = [0.0]
    for sigma in (1, 2, 3):
        seed_increases = []
        for seed in (101, 202, 303):
            path = data.ROOT / "evidence/m5_wind" / f"sigma{sigma}_seed{seed}.npz"
            with np.load(path, allow_pickle=False) as errors:
                seed_increases.append(errors["sum_mwd"].sum() / errors["count_mwd"].sum())
        m5_increases.append(round(float(np.mean(seed_increases)), 3))
    axes[1].plot(range(4), m5_increases, "o-", color=PURPLE, ms=6)
    titles = ("(a) Historical-wind forecasts",
              "(b) Contemporaneous estimation")
    for ax, title in zip(axes, titles):
        style.style(ax, title)
        ax.set(xlabel="Vector wind RMSE (m/s)",
               ylabel="Circular MAE increase (°)", xticks=range(4), xlim=(-0.12, 3.12))
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.88, wspace=0.20)
    save(fig, 10)


def figure11():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.5), width_ratios=(1.25, 1))
    style.style(a, "(a) Rolling evaluation windows", "x")
    style.style(b, "(b) Gain and uncertainty by fold", "x")
    for i, fold in enumerate(data.folds):
        start, end = map(int, fold["training_period"].split("-"))
        val = int(fold["validation_period"])
        test = int(fold["test_first"][:4])
        stop = int(fold["test_last"][:4]) + int(fold["test_last"][5:7]) / 12
        periods = ((start, end+1, "#B4CCD9", "Training"), (val, val+1, ORANGE, "Validation"),
                   (test, stop, BLUE, "Test"))
        for lo, hi, color, label in periods:
            a.barh(i, hi-lo, left=lo, height=0.52, color=color, label=label if i == 0 else None)
        point, lo, hi = point_and_bounds(data.m5["M5_four_folds", fold["fold"], "7"])
        color = BLUE if fold["fold"] == "main" else GRAY
        b.errorbar(point, i, xerr=[[point-lo], [hi-point]], fmt="o", color=color, capsize=5, ms=6)
        b.annotate(f"+{point:.2f}°", (point, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=12)
    a.set_yticks(range(4), ("F1", "F2", "F3", "Main"))
    a.set(xlabel="Year", xlim=(2000.5, 2027), ylim=(3.6, -0.6), xticks=(2001, 2010, 2019, 2026))
    a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=12)
    b.set_yticks(range(4), ("F1\n2021 H1", "F2\n2022 H1", "F3\n2023 H1", "Main\n2025–Jun 2026"))
    b.set(xlabel="Circular MAE reduction (°)", xlim=(0, 7.0), ylim=(3.6, -0.6))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.88, wspace=0.30)
    save(fig, 11)


def figure12():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.6), width_ratios=(1.45, 1))
    style.style(a, "(a) Monthly directional error")
    for series, fmt, color, label in (
        ("M0_seasonal_prior", "--D", GREEN, "M0 seasonal prior"),
        ("Wind_conditioned_estimate", "-o", BLUE, "Contemporaneous M5"),
    ):
        values = {int(r["month"]): float(r["MAE"]) for r in data.monthly if r["var"] == "mwd" and r["series"] == series}
        assert set(values) == set(range(1, 13)), (series, values)
        a.plot(range(1, 13), [values[i] for i in range(1, 13)], fmt, color=color, ms=5, label=label)
    a.set_xticks(range(1, 13), ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"))
    a.tick_params(axis="x", labelsize=10.5)
    a.set(xlabel="Month", ylabel="Circular MAE (°)", ylim=(0, 56))
    a.legend(loc="upper right", frameon=False, fontsize=10.5)
    rows = [data.m5["M5_season_description", group, "7"] for group in ("Jan–Mar", "Apr–May", "Jun")]
    labels = ("Jan–Mar", "Apr–May", "Jun")
    style.style(b, "(b) Pooled seasonal reductions", "x")
    b.axvline(0, color="#444444", lw=1, ls="--")
    for i, row in enumerate(rows):
        point, lo, hi = point_and_bounds(row)
        b.errorbar(point, i, xerr=[[point-lo], [hi-point]], fmt="o", color=BLUE, ms=5.5, capsize=3)
    b.set_yticks(range(3), labels)
    b.set_ylim(2.55, -0.55)
    b.set(xlabel="M0 minus M5 circular MAE (°)", xlim=(-0.25, 12.4))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.88, wspace=0.28)
    save(fig, 12)


def error_curves(ax, x, rows, *, ecmwf=None):
    ax.plot(x, [float(r["proposed_mae_deg"]) for r in rows], "o-", color=BLUE, ms=5, label="Proposed")
    if ecmwf is not None:
        ax.plot(x, [float(r["reference_mae_deg"]) for r in ecmwf], "s-", color=ORANGE, ms=5, label="ECMWF")
    ax.plot(x, [float(r["reference_mae_deg"]) for r in rows], "D--", color=GREEN, ms=5, label="M0 prior")
    ax.set(ylabel="Circular MAE (°)", ylim=(0, 31))


def figure13_or_14(number):
    family = "ERA5_14" if number == 13 else "buoy_84"
    rows = [data.wr(family, lead) for lead in LEADS]
    fig = plt.figure(figsize=(11, 6.2))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.18, 1), hspace=0.48, wspace=0.27)
    ax = fig.add_subplot(grid[:, 0])
    style.style(ax, "(a) Circular MAE across lead times")
    error_curves(ax, range(14), rows)
    ax.set(xlabel="Lead time (h; 180 d labelled)", xlim=(-0.4, 13.4))
    ax.set_xticks(range(14), style.lead_labels(LEADS, False), ha="center")
    ax.tick_params(axis="x", labelsize=11)
    ax.axvline(6.5, color="#777777", ls=":", lw=1)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    panels = ((slice(0, 7), "(b) Paired differences at 1–72 h"),
              (slice(7, 14), "(c) Paired differences at 120 h–180 d"))
    for i, (sl, title) in enumerate(panels):
        sub = fig.add_subplot(grid[i, 1])
        paired_panel(sub, rows[sl], style.lead_labels(LEADS[sl]), title)
        if i == 1:
            sub.set_xlabel("Proposed minus M0 circular MAE (°)")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.91)
    save(fig, number)


def figure15():
    leads = data.WEST_LEADS
    rows = [data.wr("ECMWF_120", lead) for lead in leads]
    references = [data.wr("ECMWF_120", lead, reference="ECMWF") for lead in leads]
    assert sum(int(r["n"]) for r in references) == 7747
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.9), width_ratios=(1.12, 1))
    style.style(a, "(a) Circular MAE on matched samples")
    error_curves(a, leads, rows, ecmwf=references)
    a.set_xscale("log")
    a.set_xticks(leads, list(map(str, leads)), ha="center", rotation=0)
    a.minorticks_off()
    a.set_xlabel("Lead time (h)")
    a.legend(loc="lower left", frameon=False, fontsize=12.5)
    paired_panel(b, references, style.lead_labels(leads), "(b) Proposed minus ECMWF")
    b.set_xlabel("Paired circular MAE difference (°)")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.90, wspace=0.25)
    save(fig, 15)


def main():
    global OUTPUT, DPI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--dpi", type=int, default=DPI)
    opts = parser.parse_args()
    OUTPUT, DPI = opts.out, opts.dpi
    OUTPUT.mkdir(parents=True, exist_ok=True)
    style.theme()
    for draw in (figure4, figure8, figure9, figure10, figure11, figure12):
        draw()
    figure13_or_14(13)
    figure13_or_14(14)
    figure15()


if __name__ == "__main__":
    main()
