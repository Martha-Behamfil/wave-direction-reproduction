"""First-pass time-block sensitivity for the frozen comparison families."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "_control_training"
sys.path.insert(0, str(CONTROL / "control_tools"))
from paired_block_statistics import holm

MAIN = CONTROL / "full140_window_statistics_autocorrfix_v1_20261105"
WEST = CONTROL / "newregion_formal_v2_14lead"
DAYS = (7, 14, 28)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def circular_error(prediction, observation):
    return np.abs((prediction - observation + 180) % 360 - 180)


def calendar_hour(values):
    return np.asarray(values, dtype="datetime64[h]").astype(np.int64)


def source_digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def exact_mask(*values):
    return np.logical_and.reduce([np.isfinite(v) for v in values])


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def add_compare(rows, family, lead, group, ref, expected, old_p, keys,
                n, proposed, baseline, anchor, end):
    n, proposed, baseline = [np.asarray(x, dtype=np.float64) for x in (n, proposed, baseline)]
    keys = np.asarray(keys, dtype=np.int64)
    assert n.shape == proposed.shape == baseline.shape == keys.shape
    assert np.isfinite(np.stack((n, proposed, baseline))).all()
    assert np.all(n > 0) and anchor <= keys.min() <= keys.max() <= end
    equal((proposed.sum() - baseline.sum()) / n.sum(), expected)
    rows.append(dict(family=family, lead_h=int(lead), group=group, reference=ref, n=int(n.sum()),
                     keys=keys - anchor, exposure_hours=int(end - anchor + 1),
                     sums=proposed - baseline, counts=n,
                     proposed_mae_deg=float(proposed.sum() / n.sum()),
                     reference_mae_deg=float(baseline.sum() / n.sum()),
                     difference_deg=float(expected), old_holm_7d=float(old_p)))


def load_main(rows, sources):
    table = MAIN / "full140_main_table.csv"
    archived = {(int(r["lead_hours"]), r["architecture"]): r for r in read_csv(table)}
    sources.append(table)
    for lead in sorted({k[0] for k in archived}):
        path = MAIN / f"L{lead}_paired_totals.npz"
        sources.append(path)
        with np.load(path, allow_pickle=False) as z:
            key, n = z["issue_idx"], z["n_by_issue"]
            proposed = z["proposed_error_total"]
            baselines = z["baseline_fixed_seed_mean_error_total"]
            equal((proposed[:, None] - baselines), z["paired_difference_totals"])
            for j, arch in enumerate(z["architectures"]):
                r = archived[lead, str(arch)]
                assert int(n.sum()) == int(r["n_pairs"])
                equal(proposed.sum() / n.sum(), float(r["proposed_mae_deg"]))
                equal(baselines[:, j].sum() / n.sum(), float(r["baseline_three_seed_mean_mae_deg"]))
                add_compare(rows, "SCS_DL_140", lead, "ALL", str(arch),
                            float(r["difference_proposed_minus_baseline_deg"]),
                            r["p_holm_family140"], key, n, proposed, baselines[:, j],
                            key.min(), key.max())


def load_west_reference(rows, sources):
    path = WEST / "full14_sufficient.npz"
    table = WEST / "full14_summary.csv"
    sources.extend([path, table])
    archived = {int(r["lead_h"]): r for r in read_csv(table)}
    with np.load(path, allow_pickle=False) as z:
        keys, counts = z["issue_idx"], z["counts"]
        for j, lead in enumerate(z["leads"]):
            valid = counts[:, j] > 0
            k, n = keys[valid], counts[valid, j]
            r = archived[int(lead)]
            assert int(n.sum()) == int(r["n"])
            add_compare(rows, "West_ERA5_14", lead, "ALL", "M0", float(r["difference"]),
                        r["p_Holm14"], k, n, z["error_sums"][valid, j],
                        z["M0_sums"][valid, j], keys[0], k[-1])


def load_scs_climatology(rows, sources):
    table = CONTROL / "overnight_7h_20261104/C1_legal_table.csv"
    archived = {(int(r["lead_h"]), r["contrast"]): r for r in read_csv(table)}
    sources.append(table)
    for lead in sorted({k[0] for k in archived}):
        path = CONTROL / f"handoff_sufficient_wind_20261104/01_full_window_statistics/B2legal_L{lead}_sufficient.npz"
        sources.append(path)
        with np.load(path, allow_pickle=False) as z:
            issues, counts, errors = z["issue_idx"], z["n_by_issue"], z["error_by_issue"]
            np.testing.assert_array_equal(z["target_idx"], issues + lead)
            columns = {str(key): i for i, key in enumerate(z["methods"])}
            for ref, saved_ref in (("M0", "m0"), ("season", "season")):
                r = archived[lead, f"{ref}_minus_slow"]
                assert int(counts.sum()) == int(r["n_pairs"])
                add_compare(rows, "SCS_climatology_14", lead, "ALL", ref, -float(r["point_deg"]),
                            r["p_Holm14"], issues, counts, errors[:, columns["slow"]],
                            errors[:, columns[saved_ref]], issues[0], issues[-1])


def load_buoys(rows, sources):
    directory = WEST / "physical_buoy14"
    path, table = directory / "paired_predictions.npz", directory / "summary.csv"
    sources.extend([path, table])
    archived = {(r["group"], int(r["lead_h"])): r for r in read_csv(table)}
    with np.load(path, allow_pickle=False) as z:
        target = calendar_hour(z["target_time"])
        obs, m0, mask = z["obs"], z["M0"], z["common_mask"]
        for j, lead in enumerate(z["leads"]):
            pred = z["prediction"][:, :, j]
            np.testing.assert_array_equal(mask, exact_mask(obs, m0, pred))
            key_matrix = np.broadcast_to((target - lead)[:, None], mask.shape)
            for group in ["ALL", *z["stations"]]:
                selected = mask if group == "ALL" else mask & (z["stations"] == group)[None, :]
                r = archived[str(group), int(lead)]
                assert selected.sum() == int(r["n"])
                add_compare(rows, "West_buoy_84", lead, str(group), "M0",
                            float(r["difference"]), r["p_Holm84"], key_matrix[selected],
                            np.ones(selected.sum()), circular_error(pred[selected], obs[selected]),
                            circular_error(m0[selected], obs[selected]), target[0] - lead,
                            target[-1] - lead)


def load_ecmwf(rows, sources):
    directory = WEST / "external_ECMWF10"
    path, table = directory / "paired_predictions.csv", directory / "summary.csv"
    sources.extend([path, table])
    data = read_csv(path)
    archived = {(r["group"], int(r["lead"])): r for r in read_csv(table)}
    keys = calendar_hour([r["issue"] for r in data])
    leads = np.array([int(r["lead_h"]) for r in data])
    stations = np.array([r["station"] for r in data])
    valid = np.array([r["paired_valid"] == "True" for r in data])
    assert len(set(zip(keys, stations, leads))) == len(keys)
    obs = np.array([float(r["obs_deg"]) for r in data])
    errors = {method: circular_error(np.array([float(r[f"{method}_deg"]) for r in data]), obs)
              for method in ("proposed", "M0", "ECMWF")}
    for (group, lead), r in archived.items():
        selected = valid & (leads == lead)
        if group != "ALL":
            selected &= stations == group
        assert selected.sum() == int(r["n"])
        for ref in ("ECMWF", "M0"):
            add_compare(rows, "West_ECMWF_120", lead, group, ref, float(r[f"diff_vs_{ref}"]),
                        r[f"pHolm_vs_{ref}"], keys[selected], np.ones(selected.sum()),
                        errors["proposed"][selected], errors[ref][selected], keys.min(), keys.max())


def daily_dependence(keys, sums, counts, length):
    day = keys // 24
    n = np.bincount(day, weights=counts, minlength=length)
    numer = np.bincount(day, weights=sums, minlength=length)
    daily = np.divide(numer, n, out=np.full(length, np.nan), where=n > 0)
    result = {"days_with_pairs": int(np.count_nonzero(n))}
    for lag in (1, 7, 14, 28):
        a, b = daily[:-lag], daily[lag:]
        paired = np.isfinite(a) & np.isfinite(b)
        x, y = a[paired], b[paired]
        r = np.corrcoef(x, y)[0, 1] if len(x) >= 3 and min(x.std(), y.std()) > 0 else None
        result[f"acf_lag{lag}d"] = None if r is None else float(r)
        result[f"acf_lag{lag}d_count"] = len(x)
    return result


def bootstrap_family(rows, days, replicates, seed):
    # Draw from the full calendar of each comparison. Within a calendar, the same
    # weights carry all methods and stations. A sampled empty block has S=N=0.
    hours = days * 24
    block_sizes = [(r["exposure_hours"] - 1) // hours + 1 for r in rows]
    outputs = []
    for size in sorted(set(block_sizes)):
        members = [r for r, nb in zip(rows, block_sizes) if nb == size]
        numer = np.column_stack([np.bincount(r["keys"] // hours, weights=r["sums"],
                                             minlength=size) for r in members])
        denom = np.column_stack([np.bincount(r["keys"] // hours, weights=r["counts"],
                                             minlength=size) for r in members])
        points = numer.sum(0) / denom.sum(0)
        equal(points, [r["difference_deg"] for r in members])
        rng = np.random.default_rng(seed + days * 100 + size)
        boot = np.full((replicates, len(members)), np.nan)
        for start in range(0, replicates, 4096):
            stop = min(start + 4096, replicates)
            weights = rng.multinomial(size, [1 / size] * size, size=stop - start).astype(float)
            n, s = weights @ denom, weights @ numer
            np.divide(s, n, out=boot[start:stop], where=n > 0)
        for j, row in enumerate(members):
            b = boot[:, j]
            b = b[np.isfinite(b)]
            point, block_n = points[j], denom[:, j]
            assert len(b) > replicates * 0.95 and np.count_nonzero(block_n) >= 2
            # Centered absolute-tail bootstrap, i.e. S* - theta_hat N* under H0.
            tails = int(np.sum(np.abs(b - point) >= abs(point)))
            p = (tails + 1) / (len(b) + 1)
            d = {k: v for k, v in row.items() if k not in ("keys", "sums", "counts", "exposure_hours")}
            d.update(block_days=days, calendar_blocks=size, blocks_with_pairs=int(np.count_nonzero(block_n)),
                     count_balance_index=float(block_n.sum() ** 2 / (block_n @ block_n)),
                     B_requested=replicates, B_usable=len(b), exceedances=tails,
                     p_centered=p, p_mc_se=float(np.sqrt(p * (1 - p) / len(b))),
                     mc_floor_hit=tails == 0, ci95_low=float(np.quantile(b, 0.025)),
                     ci95_high=float(np.quantile(b, 0.975)))
            outputs.append(d)
    adjusted = holm([r["p_centered"] for r in outputs])
    for row, p in zip(outputs, adjusted):
        row["holm_p"] = float(p)
    return outputs


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replicates", type=int, default=200_000)
    cli.add_argument("--seed", type=int, default=20261201)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rows, sources = [], []
    for load in (load_main, load_scs_climatology, load_west_reference, load_buoys, load_ecmwf):
        load(rows, sources)
    expected = dict(SCS_DL_140=140, SCS_climatology_14=14, West_ERA5_14=14,
                    West_buoy_84=84, West_ECMWF_120=120)
    assert {f: sum(r["family"] == f for r in rows) for f in expected} == expected
    deps = [dict(family=r["family"], lead_h=r["lead_h"], group=r["group"], reference=r["reference"],
                 **daily_dependence(r["keys"], r["sums"], r["counts"], (r["exposure_hours"] + 23) // 24))
            for r in rows]
    results = []
    for family, n in expected.items():
        members = [r for r in rows if r["family"] == family]
        for days in DAYS:
            result = bootstrap_family(members, days, args.replicates, args.seed)
            results.extend(result)
            print(f"{family} {days}d: {len(result)}/{n} comparisons", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "paired_time_block_sensitivity.csv", results)
    write_csv(args.output / "daily_dependence.csv", deps)
    config = dict(status="first-pass sensitivity on frozen R1 results", seed=args.seed, numpy=np.__version__,
                  replicates=args.replicates, block_days=DAYS, family_sizes=expected,
                  p="Centered, nonstudentized block bootstrap, approximate absolute two-sided tail with add-one",
                  ci="Pointwise percentile intervals",
                  time_aggregation="Together by issuance time, paired error sums divided by count. Fixed seed mean for SCS DL.",
                  count_balance_index="(sum n_b)^2 / sum n_b^2; measures coverage concentration, not time-series effective sample size",
                  incomplete_blocks="All calendar blocks including partial final block and empty blocks are eligible; zero-count replicates excluded",
                  source_sha256={str(p.relative_to(ROOT)): source_digest(p) for p in sources},
                  script_sha256=source_digest(Path(__file__)),
                  independent_point_discrepancy_atol_deg=1e-9)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
