"""Fit the four R3 6 h heads, locking 2024 selections before test inference."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_CONFIG = Path(os.environ["PAPER_H10_CONFIG"]) if "PAPER_H10_CONFIG" in os.environ else Path(os.environ.get("PAPER_H10_CACHE", "./scs_work/h10_cache")) / "config.json"
IN = ROOT / "configs/scs_six_hour"
ASSETS = ROOT / "model_assets/scs_preprocessing"
LEGACY_KEYS = IN
OUT = Path(os.environ.get("PAPER_6H_OUT", "./six_hour_results"))
sys.path.insert(0, str(ROOT / "code/dl_short_residual"))
sys.path.insert(0, str(ROOT / "code/regional"))
from feature_cache import H10Cache
from lightgbm_atomic_io import save_atomic, load_text

ARMS = ("full", "wave_only", "noM0relative", "noNeighbourhood")
PARAMS = dict(objective="regression", metric="mae", num_leaves=127, learning_rate=.03,
              max_depth=8, min_child_samples=50, feature_fraction=.8, bagging_fraction=.8,
              bagging_freq=5, lambda_l1=.1, lambda_l2=1., seed=208, bagging_seed=208,
              feature_fraction_seed=208, verbosity=-1, num_threads=4)
BETA = [0.] + [round(.8 + i * .02, 2) for i in range(31)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def circle_diff(a, b):
    return (np.asarray(a, dtype=np.float64) - b + 180.) % 360. - 180.


def angle(x):
    return np.degrees(np.arctan2(x[..., 0], x[..., 1])) % 360.


def linear(x, grids, w, cols):
    return angle(np.einsum("nk,nkc->nc", x[:, cols], w[grids])).astype(np.float32)


def build(x, grids, w, cols, gbm_cols, coords):
    lp = linear(x, grids, w, cols)
    rad = np.deg2rad(lp)
    matrix = np.column_stack((x[:, gbm_cols], np.sin(rad), np.cos(rad), coords))
    assert np.isfinite(matrix).all()
    return matrix, lp


def compute_model(directory, channel, xtr, xva, train_resid, valid_resid, config_sha):
    model = directory / f"gbm_{channel}.txt"
    cert = directory / f"gbm_{channel}_certificate.json"
    if cert.exists():
        record = read(cert)
        assert record["config_sha256"] == config_sha and digest(model) == record["sha256"]
        return load_text(model)
    transform = np.sin if channel == "sin" else np.cos
    training = lgb.Dataset(xtr, label=transform(train_resid).astype(np.float32))
    validation = lgb.Dataset(xva, label=transform(valid_resid).astype(np.float32))
    fitted = lgb.train(PARAMS, training, num_boost_round=4000, valid_sets=[validation],
                       callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    save_atomic(fitted, model, num_iteration=fitted.best_iteration)
    restored = load_text(model)
    delta = float(np.max(np.abs(fitted.predict(xva) - restored.predict(xva))))
    assert delta < 1e-10
    write(cert, {"config_sha256": config_sha, "sha256": digest(model),
                 "best_iteration": fitted.best_iteration, "reload_max_delta": delta})
    return restored


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = read(ASSETS / "h10_m0_overlay_provenance.json")
    coef_file = ASSETS / "h10_m0_cols279_302_by_hour.npy"
    assert digest(coef_file) == provenance["coefficient_sha256"]
    assert provenance["changed_h10_columns_0_based"] == list(range(279, 303))
    coef = np.load(coef_file, mmap_mode="r")
    cfg = read(CACHE_CONFIG)
    # Regenerated caches are checked against the frozen linear fixtures below.
    cache = H10Cache(os.environ.get("PAPER_H10_CACHE", cfg["root"]), cfg["total_rows"], cfg["points"], cfg["features"],
                     cfg["block_rows"], cfg["signature"])
    coords_path = ROOT / "model_assets/scs_feature_source/models/grid_meta.npz"
    with np.load(coords_path, allow_pickle=False) as z:
        i, j = np.where(z["ocean"].astype(bool))
        latlon = np.column_stack(((z["lat"][i] - 10)/10, (z["lon"][j] - 100)/20)).astype(np.float32)

    def features(rows, grids):
        values = cache.gather(rows, grids).copy()
        values[:, 279:303] = coef[rows]
        return values

    fixture = read(IN / "meta/R3_6h_verification_keys.json")
    rows, grids = np.array(fixture["rows"]), np.array(fixture["pts"])
    xfixture = features(rows, grids)
    settings = {}
    for arm in ARMS:
        part = "" if arm == "full" else "_" + arm
        file = IN / f"6h_weights/R3_W_L6{part}_h10m0full.npz"
        with np.load(file, allow_pickle=False) as z:
            assert str(z["overlay_sha256"]) == provenance["coefficient_sha256"]
            w, cols = z["W"], z["cols"].astype(np.int64)
            gbm_cols = z["gbm_usable_cols"].astype(np.int64) if "gbm_usable_cols" in z else cols
        assert np.array_equal(cols, gbm_cols) and w.shape == (563, len(cols), 2)
        reference = np.asarray(fixture["predictions"][arm]["pred_deg"])
        error = float(np.max(np.abs(circle_diff(linear(xfixture, grids, w, cols), reference))))
        assert error < .002, (arm, error)
        settings[arm] = w, cols, gbm_cols, digest(file), error
    write(OUT / "fixture_gate.json", {arm: {"keys": len(rows), "max_deg": settings[arm][-1]} for arm in ARMS})
    print("96-key linear gate passed for four arms", flush=True)
    if args.probe:
        return

    keys = {}
    for role in ("train", "validation"):
        with np.load(LEGACY_KEYS / f"{role}_keys_labels.npz", allow_pickle=False) as z:
            keys[role] = dict(z)
            assert np.array_equal(z["target_idx"], z["issue_idx"] + 6)
            assert z["valid"].all()
    tr, va = keys["train"], keys["validation"]
    assert tr["target_idx"].max() <= 201599 < va["target_idx"].min() <= va["target_idx"].max() <= 210383

    def material(role, w, cols, use):
        key = keys[role]
        n = len(key["issue_idx"])
        matrix = np.empty((n, len(use)+4), dtype=np.float32)
        lp = np.empty(n, dtype=np.float32)
        for i in range(0, n, 4096):
            s = slice(i, i+4096)
            grid = key["grid_id"][s]
            h = features(key["issue_idx"][s], grid)
            matrix[s], lp[s] = build(h, grid, w, cols, use, latlon[grid])
        return matrix, lp

    for arm in ARMS:
        w, cols, use, w_hash, gate = settings[arm]
        d = OUT / arm
        d.mkdir(exist_ok=True)
        config = dict(version="r3_full_m0_6h_v1", arm=arm, linear_sha256=w_hash,
                      overlay_sha256=provenance["coefficient_sha256"], fixture_max_deg=gate,
                      params=PARAMS, rounds=4000, patience=100, beta_grid=BETA,
                      train_keys_m0_independent=str(LEGACY_KEYS / "train_keys_labels.npz"),
                      train_rows=[int(tr["target_idx"].min()), int(tr["target_idx"].max())],
                      val_rows=[int(va["target_idx"].min()), int(va["target_idx"].max())],
                      n_train=len(tr["grid_id"]), n_val=len(va["grid_id"]),
                      data_sha256={n:digest(LEGACY_KEYS/n) for n in
                                   ("train_keys_labels.npz", "validation_keys_labels.npz")})
        config_path = d / "config.json"
        if config_path.exists():
            assert read(config_path) == config
        else:
            write(config_path, config)
        config_hash = digest(config_path)
        selected = d / "selection_before_test.json"
        if not selected.exists():
            print(f"{arm}: preparing train and validation matrices", flush=True)
            xtr, tlin = material("train", w, cols, use)
            xva, vlin = material("validation", w, cols, use)
            tr_rad = np.deg2rad(circle_diff(tr["truth_deg"], tlin))
            va_rad = np.deg2rad(circle_diff(va["truth_deg"], vlin))
            models = [compute_model(d, channel, xtr, xva, tr_rad, va_rad, config_hash)
                      for channel in ("sin", "cos")]
            predicted = np.degrees(np.arctan2(models[0].predict(xva), models[1].predict(xva)))
            scores = [float(np.mean(np.abs(circle_diff(vlin + beta * predicted, va["truth_deg"])))) for beta in BETA]
            write(selected, dict(beta=BETA[int(np.argmin(scores))], validation_scores=scores,
                                 config_sha256=config_hash, test_labels_used=False,
                                 model_sha256=[digest(d/f"gbm_{c}.txt") for c in ("sin","cos")]))
            del xtr, xva, tr_rad, va_rad, models
            gc.collect()
        print(f"{arm}: validation selection saved, starting test inference", flush=True)
        sel = read(selected)
        assert sel["config_sha256"] == config_hash
        assert sel["model_sha256"] == [digest(d/f"gbm_{c}.txt") for c in ("sin","cos")]
        models = [load_text(d / f"gbm_{c}.txt") for c in ("sin","cos")]
        evaluate(d, sel, models, w, cols, use, features, latlon)


def evaluate(destination, selection, models, w, cols, use, features, latlon):
    run = Path(os.environ.get("PAPER_SCS_AXIS", "./scs_work/e2_data")) / "feat.npy"
    feat = np.load(run, mmap_mode="r")
    t0, t1 = 210384, len(feat)-6
    issues = np.arange(t0,t1,dtype=np.int32)
    counts = np.zeros(len(issues), dtype=np.int32)
    stats = np.zeros((2,len(issues)), dtype=np.float64)
    beta = selection["beta"]
    point_ids = np.arange(563)
    fixture = IN / "datawell_station_keys.csv"
    with fixture.open(encoding="utf-8-sig",newline="") as f:
        stations = list(csv.DictReader(f))
    for item in stations:
        t = int((np.datetime64(item["target_hour_utc"],"h")-np.datetime64("2001-01-01T00","h"))
                /np.timedelta64(1,"h")) - 6
        item["issue_idx_6h"] = t
        item["grid_id"] = int(item["grid_pt"])
        assert t0 <= t < t1 and 0 <= item["grid_id"] < 563
    for low in range(t0,t1,16):
        high = min(low+16,t1)
        shape = (high-low,563)
        row = np.repeat(np.arange(low, high),563)
        grid = np.tile(point_ids,high-low)
        x, lin = build(features(row,grid),grid,w,cols,use,latlon[grid])
        r = np.degrees(np.arctan2(models[0].predict(x),models[1].predict(x)))
        pred = (lin+beta*r) % 360.
        sc = feat[low+6:high+6,:,:2]
        valid = np.isfinite(sc).all(axis=-1) & np.any(sc != 0.,axis=-1)
        truth = angle(sc.astype(np.float64))
        s = slice(low-t0,high-t0)
        counts[s] = valid.sum(axis=1)
        stats[:,s] = [np.where(valid,np.abs(circle_diff(p.reshape(shape),truth)),0.).sum(axis=1)
                      for p in (lin,pred)]
        for item in stations:
            t, g = item["issue_idx_6h"], item["grid_id"]
            if low <= t < high:
                item["prediction_final_deg"] = float(pred.reshape(shape)[t-low,g])
                item["prediction_linear_deg"] = float(lin.reshape(shape)[t-low,g])
        if (low-t0) % 2048 == 0:
            print(f"{destination.name}: test hour {low-t0}/{len(issues)}", flush=True)
    assert all("prediction_final_deg" in item for item in stations)
    n = int(counts.sum())
    assert n == 7311118
    np.savez_compressed(destination/"full_test_sufficient.npz", issue_idx=issues, n_by_issue=counts,
                        linear_error_total=stats[0], final_error_total=stats[1])
    write(destination/"datawell_6h_predictions.json", stations)
    write(destination/"full_test_summary.json", dict(n=n, beta=beta, linear_mae=float(stats[0].sum()/n),
                                                     final_mae=float(stats[1].sum()/n)))


if __name__ == "__main__":
    main()
