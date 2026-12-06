"""Verify archive integrity and recompute key estimates using only bundled files."""

from collections import defaultdict
import csv
import hashlib
import json
from math import fsum, isclose
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_manifest():
    entries = json.loads((ROOT / "SHA256_MANIFEST.json").read_text(encoding="utf-8"))["files"]
    for entry in entries:
        relative = PurePosixPath(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(entry["path"])
        with (ROOT / relative).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"SHA256 mismatch: {relative}")
    return len(entries)


def circular_error(forecast, observed):
    return abs((float(forecast) - float(observed) + 180.0) % 360.0 - 180.0)


def classical():
    outputs = {}
    for path in sorted((ROOT / "evidence/scs_classical/per_issue").glob("lead_*h.csv")):
        lead = int(path.stem[5:-1])
        table = rows(path.relative_to(ROOT))
        n = sum(int(row["n_valid"]) for row in table)
        values = {name: fsum(float(row[name + "_error_sum_deg"]) for row in table) / n
                  for name in ("proposed", "persistence", "ar24")}
        outputs[lead] = dict(n=n, **values, difference_vs_ar24=values["proposed"] - values["ar24"])
    assert len(outputs) == 14
    a, b = outputs[1], outputs[6]
    assert isclose(a["proposed"], 0.6947739913546193, abs_tol=1e-10)
    assert round(a["difference_vs_ar24"], 3) == 0.018
    assert isclose(b["proposed"], 4.437998035085774, abs_tol=1e-10)
    return outputs


def datawell():
    pairs = rows("evidence/datawell/hourly_pairs.csv")
    assert len(pairs) == len({row["matched_target_hour_utc"] for row in pairs}) == 14
    columns = {"ERA5": "ERA5_mwd_deg", "1 h": "proposed_1h_deg", "6 h": "proposed_6h_final_GBM_deg",
               "24 h": "proposed_24h_R3lin_deg", "M0": "M0full_new_deg"}
    results = {name: fsum(circular_error(row[field], row["obs_mean_dir_deg_raw"]) for row in pairs) / len(pairs)
               for name, field in columns.items()}
    assert round(results["ERA5"], 2) == 12.91 and round(results["6 h"], 2) == 15.54
    return dict(n=len(pairs), mean_direction_mae_deg=results)


def ecmwf():
    pairs = rows("evidence/ecmwf/paired_predictions.csv")
    keys = {(row["issue"], row["station"], row["lead_h"]) for row in pairs}
    assert len(keys) == len(pairs) == 8850
    losses = defaultdict(list)
    for row in pairs:
        if row["paired_valid"].lower() == "true":
            losses[int(row["lead_h"])].append(tuple(circular_error(row[col], row["obs_deg"])
                                                   for col in ("proposed_deg", "ECMWF_deg", "M0_deg")))
    assert sum(map(len, losses.values())) == 7747
    means = {lead: dict(n=len(values), proposed_deg=fsum(x[0] for x in values) / len(values),
                        ecmwf_deg=fsum(x[1] for x in values) / len(values),
                        m0_deg=fsum(x[2] for x in values) / len(values)) for lead, values in sorted(losses.items())}
    assert means[360]["n"] == 741
    assert round(means[360]["proposed_deg"] - means[360]["ecmwf_deg"], 2) == -5.10
    return means


def main():
    result = {"manifest_files_verified": verify_manifest(), "scs_classical": classical(),
              "scs_datawell": datawell(), "us_west_ecmwf": ecmwf()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
