"""Reproduce the two rows of Table 11(f) from the public Datawell subset."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import atan2, cos, degrees, fsum, hypot, isfinite, radians, sin
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parents[2]
COLUMNS = {"M0": "M0full_new_deg", "ERA5": "ERA5_mwd_deg", "1 h": "proposed_1h_deg",
           "6 h": "proposed_6h_final_GBM_deg", "24 h": "proposed_24h_R3lin_deg"}
EXPECTED = {"mean": (41.17, 12.91, 12.70, 15.54, 25.62), "peak": (42.02, 13.76, 13.54, 16.39, 26.47)}


def read_csv(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(text):
    return float(text) if text not in ("", "MM") else float("nan")


def wave_mean(spectrum):
    angles, weights = [], []
    for row in spectrum:
        angle, density, width = (numeric(row[col]) for col in ("direction_deg", "spectral_density_m2_hz", "bin_width_hz"))
        weight = density * width
        if isfinite(angle) and isfinite(weight) and weight > 0:
            angles.append(radians(angle))
            weights.append(weight)
    x = fsum(w * cos(a) for a, w in zip(angles, weights, strict=True))
    y = fsum(w * sin(a) for a, w in zip(angles, weights, strict=True))
    return degrees(atan2(y, x)) % 360, hypot(x, y) / fsum(weights)


def error(predicted, observed):
    return abs((float(predicted) - float(observed) + 180.0) % 360.0 - 180.0)


def main(root, review_root=None):
    data = "data/datawell/raw/"
    evidence = "evidence/datawell/"
    by_hour = lambda r: r["target_hour_utc"]
    spectra = defaultdict(list)
    for row in read_csv(root, data + "directional_spectra.csv"):
        spectra[by_hour(row)].append(row)
    summaries = {by_hour(row): row for row in read_csv(root, data + "observed_wave_summaries.csv")}
    pairs = {row["matched_target_hour_utc"]: row for row in read_csv(root if review_root is None else review_root, evidence + "hourly_pairs.csv")}
    assert set(summaries) == set(pairs) == set(spectra) and len(pairs) == 14
    displacement = defaultdict(list)
    for row in read_csv(root, data + "april_displacement.csv"):
        smry = summaries[by_hour(row)]
        stamp = datetime.fromisoformat(row["timestamp_utc"].removesuffix("Z")).replace(microsecond=0)
        assert datetime.fromisoformat(smry["block_start_utc"]) <= stamp <= datetime.fromisoformat(smry["block_end_utc"])
        displacement[by_hour(row)].append(stamp)
    assert set(displacement) == {k for k, value in summaries.items() if value["source_format"] == "DWR-MkIII"}
    for hour, stamps in displacement.items():
        assert min(stamps).isoformat() == summaries[hour]["block_start_utc"]
        assert max(stamps).isoformat() == summaries[hour]["block_end_utc"]
    errors = []
    for hour, paired in pairs.items():
        assert len(spectra[hour]) == (64 if hour in displacement else 100)
        mean, resultant = wave_mean(spectra[hour])
        errors.append(error(mean, paired["obs_mean_dir_deg_raw"]))
        assert errors[-1] <= 0.000051, (hour, mean, paired["obs_mean_dir_deg_raw"])
        assert abs(resultant - float(paired["qc_R_resultant_length"])) <= 0.00000051
        assert error(summaries[hour]["peak_direction_deg"], paired["obs_peak_dir_deg_raw"]) < 1e-9
    comparison = {}
    for row, label in (("mean", "obs_mean_dir_deg_raw"), ("peak", "obs_peak_dir_deg_raw")):
        values = {name: fsum(error(record[col], record[label]) for record in pairs.values()) / len(pairs)
                  for name, col in COLUMNS.items()}
        assert tuple(round(v, 2) for v in values.values()) == EXPECTED[row]
        comparison[row] = values
    result = dict(
        paired_hours=len(pairs), counts_by_window=dict(Counter(s["window"] for s in summaries.values())),
        observed_mean_max_difference_deg=max(errors), displacement_rows=sum(map(len, displacement.values())),
        table_11f_circular_mae_deg=comparison,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT,
                        help="Root containing the Datawell observations (defaults to the repository root)")
    parser.add_argument("--predictions-root", "--review-root", dest="predictions_root", type=Path,
                        help="Optional root containing the paired predictions (defaults to --root)")
    args = parser.parse_args()
    main(args.root, args.predictions_root)
