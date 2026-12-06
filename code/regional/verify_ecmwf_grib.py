"""Decode the deposited ECMWF messages and verify all paired station values."""

import argparse
import csv
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

import eccodes as ec


ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(data):
    coords = {item["station"]: (float(item["latitude"]), float(item["longitude"]) % 360)
              for item in rows(data / "evaluation_grid.csv")}
    reference = {(item["issue"], item["lead_h"], item["station"]): float(item["ECMWF_deg"])
                 for item in rows(data / "paired_observations.csv")}
    files = rows(data / "forecast_inventory.csv")
    checked = set()
    largest = 0.0
    for item in files:
        issue = item["issue_utc"][:13]
        lead = item["lead_h"]
        path = data / item["archive_file"]
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == item["message_sha256"], path
        with path.open("rb") as stream:
            message = ec.codes_grib_new_from_file(stream)
            assert message is not None, path
            try:
                assert int(ec.codes_get(message, "paramId")) == 140230, path
                assert int(ec.codes_get(message, "dataDate")) == int(issue[:10].replace("-", "")), path
                assert int(ec.codes_get(message, "dataTime")) == int(issue[11:13]) * 100, path
                assert int(ec.codes_get(message, "endStep")) == int(lead), path
                for station, (lat, lon) in coords.items():
                    key = issue, lead, station
                    assert key not in checked, key
                    point = ec.codes_grib_find_nearest(message, lat, lon, is_lsm=False, npoints=1)[0]
                    value = float(point["value"])
                    delta = abs((value - reference[key] + 180.0) % 360.0 - 180.0)
                    assert isfinite(value) and 0.0 <= value <= 360.0 and delta < 1e-4, (key, value, delta)
                    largest = max(largest, delta)
                    checked.add(key)
                assert ec.codes_grib_new_from_file(stream) is None, path
            finally:
                ec.codes_release(message)
    assert len(files) == 1770 and len(coords) == 5 and len(checked) == len(reference) == 8850
    return {"messages_checked": len(files), "station_values_checked": len(checked),
            "max_circular_difference_deg": largest, "eccodes_api_version": ec.codes_get_api_version()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/ecmwf")
    parser.add_argument("--out", type=Path, default=ROOT / "output/ecmwf_grib_verification.json")
    args = parser.parse_args()
    result = verify(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2) + "\n"
    args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
