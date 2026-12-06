"""Rebuild the SCS mean-direction prior and reproduce archive validation scores."""

import csv
import os
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROL = Path(os.environ.get("PAPER_SCS_WORK","./scs_work")).resolve()
MODELS = ROOT/"model_assets/scs_feature_source/models"
AXIS = Path(os.environ.get("PAPER_SCS_AXIS",CONTROL/"e2_data")).resolve()
OUT = CONTROL/"refitted_climatology"

def clock_values():
    times=np.load(AXIS/"times.npy")
    days=times.astype("datetime64[D]")
    return dict(doy=((days-days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)+1).astype(float),hour=(times.astype("datetime64[h]")-days).astype(int).astype(float))
FIELDS = ("mwd", "mdww", "mdts")
LEADS = (1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720)
TRAIN_END, VAL_END = 201600, 210384


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(feat, year, doy, hour, doy_bins, hour_bins):
    shapes = len(doy_bins), len(hour_bins), feat.shape[1]
    by_year = np.zeros((23, 6, shapes[0] * shapes[1], shapes[2]), dtype=np.float64)
    for i, y in enumerate(range(2001, 2024)):
        rows = np.flatnonzero(year[:TRAIN_END] == y)
        assert len(rows) in (8760, 8784) and np.diff(rows).max() == 1
        for part in np.array_split(rows, 5):
            day = (doy[part, None] - doy_bins + 182.625) % 365.25 - 182.625
            hr = (hour[part, None] - hour_bins + 12) % 24 - 12
            kernel = np.exp(-0.5 * (day / 10) ** 2)[:, :, None] * np.exp(-0.5 * (hr / 3) ** 2)[:, None, :]
            kernel = np.ascontiguousarray(kernel.reshape(len(part), -1), dtype=np.float32)
            sc = np.ascontiguousarray(feat[part[0]:part[-1] + 1, :, :6], dtype=np.float32)
            assert np.isfinite(sc).all()
            bulk = kernel.T @ sc.reshape(len(part), -1)
            by_year[i] += bulk.reshape(-1, shapes[2], 6).transpose(2, 0, 1)
        print("accumulated", y, flush=True)

    def normalise(values):
        result = {}
        for j, field in enumerate(FIELDS):
            s, c = values[2*j:2*j+2]
            r = np.hypot(s, c)
            assert np.all(r > 0)
            result[f"m0_s_{field}"] = (s / r).reshape(shapes).astype(np.float32)
            result[f"m0_c_{field}"] = (c / r).reshape(shapes).astype(np.float32)
        return result

    return normalise(by_year.sum(0)), normalise(by_year[-5:].sum(0))


def interpolate(arr, doy, hour, doy_bins, hour_bins):
    i = np.searchsorted(doy_bins, doy).clip(1, len(doy_bins) - 1)
    j = np.searchsorted(hour_bins, hour).clip(1, len(hour_bins) - 1)
    a = ((doy - doy_bins[i-1]) / (doy_bins[i] - doy_bins[i-1])).clip(0, 1)[:, None]
    b = ((hour - hour_bins[j-1]) / (hour_bins[j] - hour_bins[j-1])).clip(0, 1)[:, None]
    return ((1-a)*(1-b)*arr[i-1, j-1] + (1-a)*b*arr[i-1, j]
            + a*(1-b)*arr[i, j-1] + a*b*arr[i, j])


def validate(feat, doy, hour, db, hb, table):
    labels = feat[TRAIN_END:VAL_END, :, :2].astype(np.float64)
    assert np.isfinite(labels).all() and np.any(labels != 0, axis=2).all()
    truth = np.rad2deg(np.arctan2(labels[..., 0], labels[..., 1]))
    args = (doy[TRAIN_END:VAL_END], hour[TRAIN_END:VAL_END], db, hb)
    prior = np.rad2deg(np.arctan2(interpolate(table["m0_s_mwd"], *args),
                                 interpolate(table["m0_c_mwd"], *args)))
    error = np.abs((prior - truth + 180) % 360 - 180)
    common = np.arange(72, VAL_END - TRAIN_END - 720)
    return {h: float(error[common + h].mean()) for h in LEADS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feat_path = AXIS / "feat.npy"
    feat = np.load(feat_path, mmap_mode="r")
    year = np.load(AXIS / "year.npy", mmap_mode="r")
    clk=clock_values()
    with np.load(MODELS / "grid_meta.npz") as grid:
        doy, hour = clk["doy"].astype(float), clk["hour"].astype(float)
        db, hb = grid["doy_bins"].astype(float), grid["hour_bins"].astype(float)
    assert year[TRAIN_END - 1] == 2023 and (year[TRAIN_END:VAL_END] == 2024).all()
    full, reconstructed = build(feat, year, doy, hour, db, hb)
    with np.load(MODELS / "m0_table.npz") as old:
        old = dict(old)
    reconstruct_delta = {k: float(np.max(np.abs(old[k]-v))) for k, v in reconstructed.items()}
    angle_delta = {}
    for field in FIELDS:
        s, c = f"m0_s_{field}", f"m0_c_{field}"
        a, b = (np.rad2deg(np.arctan2(z[s].astype(float), z[c].astype(float)))
                for z in (old, reconstructed))
        angle_delta[field] = float(np.abs((a - b + 180) % 360 - 180).max())
    # The archived rebuild has a 0.0104° maximum in one weak-resultant swell bin.
    assert angle_delta["mwd"] < 0.002 and max(angle_delta.values()) < 0.012, angle_delta
    scores = {"last5y_2019-2023": validate(feat, doy, hour, db, hb, old),
              "all_train_2001-2023": validate(feat, doy, hour, db, hb, full)}
    archive = ROOT / "configs/scs_axis/m0_validation_2024.csv"
    discrepancy = []
    with archive.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            lead, candidate = int(row["lead_h"]), row["candidate"]
            if candidate in scores and lead in LEADS:
                discrepancy.append(abs(scores[candidate][lead] - float(row["val2024_mae_primary_continuous_axis"])))
    assert len(discrepancy) == 26 and max(discrepancy) < 2e-5
    means = {k: float(np.mean(list(v.values()))) for k, v in scores.items()}
    assert means["all_train_2001-2023"] < means["last5y_2019-2023"] - 0.005
    asset = OUT / "m0_table.npz"
    np.savez_compressed(asset, **full)
    record = dict(status="selected_from_R2_2024_prior_comparison",
                  primary_candidate="all_train_2001-2023", selection_inputs=means,
                  test_phase_accessed=False, max_old_table_component_delta=reconstruct_delta,
                  max_old_table_angle_delta_deg=angle_delta,
                  max_second_machine_validation_difference=max(discrepancy),
                  validation_by_lead=scores, table_sha256=digest(asset),
                  feat_sha256=digest(feat_path), program_sha256=digest(Path(__file__)),
                  fit_target_last_row=TRAIN_END-1, validation_target_last_row=VAL_END-1)
    (OUT / "selection_and_provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
