"""Replay the registered historical-wind cases with the R3 frozen 6 h head."""

import argparse

import numpy as np

from run_r3_clean_6h import (ASSETS, CONTROL, IN, OUT, H10Cache, build, circle_diff,
                            digest, load_text, read, write)
from e23_replay import load_feature_pipeline
from probe_clean6h_inputs import (aligned_perturbed_features, gather_original_features,
                                 load_test_records)
from run_clean6h_wind_sensitivity import vector_noise


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    output = OUT.parent / '6h_final_historical_wind_sensitivity'
    output.mkdir(exist_ok=True)
    run = OUT / "full"
    selection_path = run / "selection_before_test.json"
    selection = read(selection_path)
    model_paths = [run / f"gbm_{c}.txt" for c in ("sin", "cos")]
    assert [digest(p) for p in model_paths] == selection["model_sha256"]
    models = [load_text(p) for p in model_paths]
    beta = float(selection["beta"])
    w_path = IN / "6h_weights/R3_W_L6_h10m0full.npz"
    with np.load(w_path, allow_pickle=False) as z:
        weights, cols = z["W"], z["cols"]
    overlay = ASSETS / "h10_m0_cols279_302_by_hour.npy"
    provenance = read(ASSETS / "h10_m0_overlay_provenance.json")
    assert digest(overlay) == provenance["coefficient_sha256"]
    coefficient = np.load(overlay, mmap_mode="r")
    inp = CONTROL / "task_followup_20261104/03_wind_inputs/clean6h_inputs_11388.npz"
    with np.load(inp, allow_pickle=False) as keys:
        take = np.linspace(0,len(keys["issue_idx"])-1,20,dtype=int) if args.probe else slice(None)
        t, g, truth, valid, old_frozen = [keys[k][take] for k in
                                        ("issue_idx", "grid_id", "truth_deg", "valid", "h10")]
    cfg = read(CONTROL / "h10_cache_config.json")
    assert cfg["signature"] == provenance["base_cache_signature"]
    cache = H10Cache(cfg["root"], cfg["total_rows"], cfg["points"], cfg["features"],
                     cfg["block_rows"], cfg["signature"])
    frozen = cache.gather(t,g).copy()
    cache_delta = float(np.max(np.abs(frozen-old_frozen)))
    del old_frozen
    assert cache_delta < 1e-4
    frozen[:,279:303] = coefficient[t]
    runtime = read(CONTROL / "runtime_paths.json")
    source = next((CONTROL / "handoff_e23_20261104").rglob("e23_ours_full.py"))
    v7 = next((CONTROL / "handoff_e23_20261104").rglob("v7_weights_main.npz"))
    tables = CONTROL / "runtime/model_pkg/models"
    raw = runtime["raw"]
    p = load_feature_pipeline(source,v7,tables,raw)
    with np.load(v7,allow_pickle=False) as z:
        i,j = np.where(z["ocean"].astype(bool))
        pos = np.column_stack(((z["lat"][i]-10)/10,(z["lon"][j]-100)/20)).astype(np.float32)

    def predict(features):
        x, linear = build(features,g,weights,cols,cols,pos[g])
        residue = np.degrees(np.arctan2(models[0].predict(x),models[1].predict(x)))
        return (linear+beta*residue)%360

    records, offset, _ = load_test_records(p,raw)
    zero = gather_original_features(p,records,offset,t,g)
    zero[:,279:303] = coefficient[t]
    base = predict(frozen)
    anchored = predict(aligned_perturbed_features(frozen,zero,zero))
    raw_delta = np.abs(circle_diff(predict(zero),base))
    zero_delta = float(np.max(np.abs(circle_diff(anchored,base))))
    assert zero_delta < 1e-8
    base_error = np.abs(circle_diff(base,truth))
    zero_gate = dict(n=int(valid.sum()), cache_material_max_diff=cache_delta,
                     raw_feature_max_diff=float(np.max(np.abs(frozen-zero))),
                     raw_prediction_max_diff_deg=float(raw_delta.max()),
                     anchored_max_diff_deg=zero_delta,
                     base_mae_deg=float(base_error[valid].mean()))
    write(output / ("probe20.json" if args.probe else "zero_gate.json"),zero_gate)
    print("Zero perturbation fixture:", zero_gate, flush=True)
    if args.probe:
        return
    config_path = output / "config.json"
    config = dict(version="R3_frozen_6h_fullM0_history_wind", beta=beta,
                  inputs_sha256=digest(inp), weight_sha256=digest(w_path),
                  selection_sha256=digest(selection_path), source_sha256=p.SOURCE_SHA256,
                  overlay_sha256=provenance["coefficient_sha256"],
                  seeds=[101,202,303], sigmas=[1,2,3], test_refit=False)
    if config_path.exists():
        assert read(config_path)==config
    else:
        write(config_path,config)
    binding = digest(config_path)
    for sigma in (1,2,3):
        for seed in (101,202,303):
            path = output / f"L6_sigma{sigma}_seed{seed}.npz"
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:
                    assert str(saved["config_sha256"])==binding
                    np.testing.assert_array_equal(saved["issue_idx"],t)
                continue
            du,dv = vector_noise(records["u"].shape,pos[:,0],pos[:,1],seed,sigma)
            rmse = float(np.sqrt(np.mean(du.astype(float)**2+dv.astype(float)**2)))
            assert abs(rmse-sigma) < 1e-5
            noisy = dict(records,u=records["u"]+du,v=records["v"]+dv)
            rebuilt = gather_original_features(p,noisy,offset,t,g)
            rebuilt[:,279:303] = coefficient[t]
            pred = predict(aligned_perturbed_features(frozen,zero,rebuilt))
            errors = np.abs(circle_diff(pred,truth))
            temp = path.with_suffix(".part")
            with temp.open("wb") as f:
                np.savez_compressed(f,issue_idx=t,grid_id=g,target_idx=t+6,valid=valid,
                                    truth_deg=truth,base_prediction_deg=base,prediction_deg=pred,
                                    base_error_deg=base_error,error_deg=errors,difference_deg=errors-base_error,
                                    measured_vector_rmse=rmse,seed=seed,config_sha256=binding)
            temp.replace(path)
            print(f"Completed sigma={sigma} seed={seed}: delta={np.mean((errors-base_error)[valid]):.6f}",flush=True)


if __name__ == "__main__":
    main()
