"""Try the portable R2 GRU direct/residual pair on the controller's data."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("PAPER_SCS_WORK", "./scs_work")).resolve()
CONTROL = HERE
WORK = HERE / "controller_round_2"
SHARED = ROOT / "configs/dl_shared"
ASSETS = ROOT / "model_assets/scs_preprocessing"

def install_environment():
    HERE.mkdir(parents=True, exist_ok=True)
    os.environ["OE_RUN_DIR"] = str(HERE)
    config = Path(os.environ.get("PAPER_H10_CONFIG", HERE / "h10_cache/config.json")).resolve()
    os.environ["OE_H10_CACHE_CONFIG"] = str(config)
    os.environ["PAPER_SCS_AXIS"] = str(Path(os.environ.get("PAPER_SCS_AXIS", HERE/"e2_data")).resolve())
    sys.path[:0] = [str(ROOT/"code/dl_short_residual"), str(ROOT/"code/dl_shared"), str(ROOT/"code/dl_controller_training")]
    return config

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_training_record(record, folder, group, arch, seed, target, steps, validation_digest):
    assert (record["group"], record["arch"], record["seed"], record["target_mode"]) == (group, arch, seed, target)
    assert record["steps_total"] == record["steps_run_this_process"] == steps
    assert record["resumed_from_step"] == 0 and record["hard_stopped_at"] is None
    assert record["n_val"] == 4096 and record["val_digest"] == validation_digest
    assert record["train_target_max_row_observed"] <= 201599
    assert 201600 <= min(record["val_target_rows"]) <= max(record["val_target_rows"]) <= 210383
    assert record["val_history"][-1]["step"] == steps
    assert np.isfinite(record["val_best_loss"])
    assert record["checkpoints"]["best_sha256"] == digest(folder / "best.pt")
    assert (folder / "last.pt").stat().st_size > 0


def main():
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=24)
    cli.add_argument("--new-m0", action="store_true")
    cli.add_argument("--arch", default="gru", choices=("gru", "lstm", "tcn", "itrans", "convlstm_spatial"))
    cli.add_argument("--group", default="long", choices=("long", "180d"))
    cli.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    cli.add_argument("--queue", action="store_true")
    cli.add_argument("--wait-for-queue", action="store_true")
    cli.add_argument("--spatial-graph", action="store_true")
    cli.add_argument("--backend-check", action="store_true")
    args = cli.parse_args()
    if args.queue and (args.steps != 8000 or not args.new_m0):
        cli.error("--queue requires --new-m0 --steps 8000")
    if args.backend_check and (args.queue or args.arch != "convlstm_spatial" or not args.new_m0):
        cli.error("--backend-check uses only the separate ConvLSTM full-M0 pilot")
    if not args.new_m0:
        cli.error("Use --new-m0 to reproduce the selected full-training-period model")
    config = install_environment()
    if args.queue:
        queue = HERE / "controller_round_4"
        queue.mkdir(exist_ok=True)
        # Exclusive creation prevents a second process from taking the same GPU queue.
        lock_path = queue / "paired_training.lock"
        while True:
            try:
                with lock_path.open("x", encoding="utf-8") as lock:
                    lock.write(str(os.getpid()))
                break
            except FileExistsError:
                if not args.wait_for_queue:
                    raise
                print("Waiting for the existing training queue to release its lock", flush=True)
                time.sleep(30)
        import atexit
        atexit.register(lock_path.unlink, missing_ok=True)
    WORK.mkdir(exist_ok=True)
    os.environ["R2_TRACE"] = "1" if args.steps == 24 else "0"
    from cached_aux import combine, get_cache
    import r2_train_tx as train
    spec = read(SHARED / "protocol.json")
    cfg = read(config)
    cache = get_cache()
    assert all(cache.ready(i) for i in range((cache.total_rows + 511) // 512))
    tx = sys.modules["_tx_common"]
    predictor = tx.Predictor
    provenance = None
    if args.new_m0:
        asset = ASSETS
        provenance = read(asset / "h10_m0_overlay_provenance.json")
        m0, eof, overlay = (asset / n for n in ("m0_table.npz", "eof_basis_h10.npz",
                                               "h10_m0_cols279_302_by_hour.npy"))
        for file, name in ((m0, "m0"), (eof, "eof"), (overlay, "coefficient")):
            assert digest(file) == provenance[f"{name}_sha256"]
        assert cache.features == 347  # Numerical compatibility is checked against the feature builder below.
        coefficient = np.load(overlay, allow_pickle=False, mmap_mode="r")

        def with_new_m0():
            obj = predictor()
            with np.load(m0, allow_pickle=False) as p, np.load(eof, allow_pickle=False) as basis:
                obj.M0 = dict(p)
                obj.EOF = dict(basis)
            return obj

        tx.Predictor = with_new_m0

    def training_aux(ax, rows, grids):
        old = combine(rows, grids, ax["SLOW11"])
        if provenance is not None:
            old[:, 279:303] = coefficient[rows]
        return old
    axis = train.load_axis()
    print("paired training axis ready", flush=True)
    original, chunked = train.make_build_aux(axis)
    check = []
    rng = np.random.default_rng(20261201)
    for center in (511, 4344, 100000, 175320, 201600, 210384, 223200):
        rows = center + rng.integers(-72, 73, 256)
        grids = rng.integers(0, axis["n"], 256)
        before = time.perf_counter()
        reference, frozen = original(rows, grids), chunked(rows, grids)
        original_sec = time.perf_counter() - before
        before = time.perf_counter()
        fast = training_aux(axis, rows, grids)
        fast_sec = time.perf_counter() - before
        np.testing.assert_array_equal(np.isfinite(reference), np.isfinite(fast))
        np.testing.assert_array_equal(np.isfinite(frozen), np.isfinite(fast))
        check.append(dict(center=center, n=len(rows), max_abs_training=float(np.max(abs(reference-fast))),
                          max_abs_validation=float(np.max(abs(frozen-fast))),
                          combined_old_seconds=original_sec, fast_seconds=fast_sec))
    gate = dict(cache_signature=cfg["signature"], max_tolerance=1e-4, checks=check,
                accepted=all(max(item["max_abs_training"], item["max_abs_validation"]) < 1e-4
                             for item in check))
    gate_name = "h10_full_period_cache_check.json" if args.new_m0 else "h10_cache_check.json"
    if args.backend_check:
        gate_name = "h10_spatial_check_" + ("graph.json" if args.spatial_graph else "eager.json")
    (WORK / gate_name).write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print("cache gate:", gate, flush=True)
    if not gate["accepted"]:
        raise SystemExit("cache gate detected an input difference")

    def load_list(group):
        info = next(x for x in spec["validation"] if x["group"] == group)
        with np.load(SHARED / f"validation_{group}.npz", allow_pickle=False) as f:
            data = dict(f)
        keys = np.column_stack((data["issue_idx"], data["grid_id"])).astype("<i4")
        assert hashlib.sha256(keys.tobytes()).hexdigest() == info["digest"]
        return data, info

    def make_aux(ax):
        def build(rows, grids):
            return training_aux(ax, rows, grids)
        return build, chunked

    train.load_list, train.make_build_aux = load_list, make_aux
    folder = "cache_trial" if args.steps == 24 else "paired_training"
    if args.new_m0:
        folder += "_full_period_M0"
    if args.backend_check:
        folder = "spatial_backend_check_" + ("graph" if args.spatial_graph else "eager")
    out = WORK / folder
    targets = ("direct", "residual_m0")
    if args.queue:
        with (SHARED / "training_assignments.csv").open(encoding="utf-8-sig", newline="") as f:
            local = [(r["group"], r["arch"], int(r["seed"]), r["target"])
                     for r in csv.DictReader(f) if r["owner"] == "controller"]
        expected = {(group, arch, seed, target)
                    for group in ("long", "180d")
                    for arch in ("lstm", "gru", "tcn", "itrans", "convlstm_spatial")
                    for seed in (42, 43, 44) for target in targets}
        assert len(local) == len(expected) and set(local) == expected
        groups = sorted({job[:3] for job in local}, key=lambda job: (job[1] == "convlstm_spatial", job[2], job[0], job[1]))
    else:
        groups = [(args.group, args.arch, args.seed)]
    out.mkdir(exist_ok=True)
    state = dict(total_pairs=len(groups), complete=[], failed={})

    def save_json(path, value):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    for group, arch, seed in groups:
        key = f"{group}_{arch}_{seed}"
        state["current"] = key
        if args.queue:
            save_json(queue / "paired_training_state.json", state)
        acceptance = out / ("pair_acceptance.json" if (group, arch, seed) == ("long", "gru", 42) else
                            f"pair_acceptance_{key}.json")
        try:
            results = []
            for target, tag in zip(targets, ("r2direct", "r2resm0")):
                folder = out / f"{arch}__{group}__s{seed}__{tag}_shared4096_fullM0_v2"
                record_path = folder / "record.json"
                validation_digest = next(x["digest"] for x in spec["validation"] if x["group"] == group)
                if args.queue and record_path.exists():
                    record = read(record_path)
                    check_training_record(record, folder, group, arch, seed, target, args.steps, validation_digest)
                    print(f"validated existing training record and weight hash: {key} {target}", flush=True)
                else:
                    result = train.train_one(axis, group, arch, seed, target, args.steps,
                                             12 if args.steps == 24 else 250, out,
                                             lambda m: print(m, flush=True))
                    record = result["record"]
                    del result
                    check_training_record(record, folder, group, arch, seed, target, args.steps, validation_digest)
                results.append(record)
            assert results[0]["first5_batches_keys_sha256"] == results[1]["first5_batches_keys_sha256"]
            pair = dict(cache=cfg["signature"], m0_overlay=provenance,
                        arm_steps=args.steps, paired_records=results)
            if acceptance.exists():
                assert read(acceptance) == pair
            else:
                save_json(acceptance, pair)
            state["complete"].append(key)
            print(f"paired validation passed: {key}", flush=True)
        except Exception as exc:
            if not args.queue:
                raise
            import traceback
            state["failed"][key] = repr(exc)
            traceback.print_exc()
    if args.queue:
        state["current"] = None
        save_json(queue / "paired_training_state.json", state)
        if state["failed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
