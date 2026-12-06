"""Run numerical checks using the unified reproduction repository."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import quick_verify


ROOT = Path(__file__).resolve().parent


def checked_output(command):
    p = subprocess.run([sys.executable, "-X", "utf8", *map(str, command)],
                       cwd=ROOT, text=True, encoding="utf-8", capture_output=True, check=False)
    if p.returncode:
        raise RuntimeError(f"{command[0]} exited with {p.returncode}\n{p.stdout}\n{p.stderr}")
    return json.loads(p.stdout)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_public_manifest(data):
    entries = json.loads((data / "SHA256_MANIFEST.json").read_text(encoding="utf-8"))["files"]
    for record in entries:
        name = PurePosixPath(record["path"])
        assert not name.is_absolute() and ".." not in name.parts, name
        with (data / name).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == record["sha256"], name
    return len(entries)


def cross_check(data):
    verify = check_public_manifest(data)
    inventory = rows(data / "data/ecmwf/forecast_inventory.csv")
    assert len(inventory) == len({(r["issue_utc"], r["lead_h"]) for r in inventory}) == 1770
    for row in inventory:
        with (data / "data/ecmwf" / row["archive_file"]).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == row["message_sha256"], row["archive_file"]
    public = rows(data / "data/ecmwf/paired_observations.csv")
    review = quick_verify.rows("evidence/ecmwf/paired_predictions.csv")
    assert len(public) == len(review) == 8850
    for a, b in zip(public, review, strict=True):
        assert all(b[k] == x for k, x in a.items()), a
    ndbc = rows(data / "data/ndbc/hourly_station_observations.csv")
    assert len(ndbc) == 21720 and sum(r["included_in_14lead_common_sample"] == "True" for r in ndbc) == 19211
    tr = checked_output([ROOT / "code/field_observations/reproduce_table11f.py",
                         "--root", data, "--predictions-root", ROOT])
    return {"public_manifest_verified": verify, "ecmwf_original_messages_verified": len(inventory),
            "ndbc_station_hours": len(ndbc), "ndbc_common_station_hours": 19211, "table_11f": tr}


def check_cpu():
    # The portable reference script writes a JSON beside itself. Run it on
    # a scratch copy so the deposited fixture remains unchanged.
    with TemporaryDirectory(prefix="oe_review_cpu_") as temp:
        target = Path(temp) / "fixture"
        copytree(ROOT / "examples/us_west_14lead", target)
        result = checked_output([target / "portable_newregion14_inference.py"])
        assert result["checked_site_lead_predictions"] == 210
        assert not result["labels_or_fitting_accessed"]
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path,
                   help="Optional data root for cross-checks. For this release, install the ECMWF asset and pass the repository root.")
    p.add_argument("--cpu-fixture", action="store_true", help="Replay the 210 frozen West Coast predictions")
    p.add_argument("--log", type=Path, help="Optional JSON output path")
    args = p.parse_args()
    timings = {}
    start = perf_counter()
    result = {"review_manifest_verified": quick_verify.verify_manifest(), "scs_classical": quick_verify.classical(),
              "scs_datawell": quick_verify.datawell(), "us_west_ecmwf": quick_verify.ecmwf()}
    timings["review_standard_library"] = round(perf_counter() - start, 3)
    if args.data_root:
        start = perf_counter()
        result["public_cross_check"] = cross_check(args.data_root.resolve())
        timings["public_cross_check"] = round(perf_counter() - start, 3)
    if args.cpu_fixture:
        start = perf_counter()
        result["cpu_fixture"] = check_cpu()
        timings["cpu_fixture"] = round(perf_counter() - start, 3)
    result.update(status="passed", elapsed_seconds=timings)
    report = json.dumps(result, indent=2)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
