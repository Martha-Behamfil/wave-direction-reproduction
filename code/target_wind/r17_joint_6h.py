"""Run the matched 6 h experiment using contiguous hourly h10 context."""
import argparse
import json
from pathlib import Path

import numpy as np

import r17_joint_ridge as ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--axis", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(args.output)

    root = ridge.ROOT
    axis = np.load(args.axis, mmap_mode="r", allow_pickle=False)
    meta = np.load(root / "model_assets/scs_m5/v7_weights_main.npz", allow_pickle=False)
    models = root / "model_assets/scs_feature_source/models"
    builder = ridge.make_h9_h10_builder(
        meta, np.load(models / "m0_table.npz", allow_pickle=False),
        np.load(models / "eof_basis_h10.npz", allow_pickle=False))
    expected = np.load(root / "evidence/target_wind/components_legal_persample.npz", allow_pickle=False)
    source = np.load(root / "evidence/target_wind/material24_72.npz", allow_pickle=False)
    material = {key: expected[key] for key in ("issue_idx", "grid_id", "L6_truth_deg", "L6_valid")}
    for key in ("issue_idx", "grid_id"):
        assert np.array_equal(material[key], source[key])
    material["h10"] = source["h10"]
    assert axis.shape == (223376, 563, 8)
    assert ridge.axis_index("2025-01-01") == 210384

    # Probe both adjacent hours and sampled training rows against one contiguous record.
    start = ridge.axis_index("2001-07-01")
    probe = start + np.array([169, 170, 181, 193, 217])
    points = np.array([0, 281, 562])
    complete = builder(ridge.rec_for(axis, start, int(probe[-1]) + 1), 0)
    block = ridge.per_grid_features(axis, builder, start, probe, points)
    max_gap = float(np.max(np.abs(complete[probe-start][:, points]-block)))
    assert max_gap < 2e-5
    del complete, block

    # Keep the pre-existing short-lead diagnostic's sample density on both arms.
    # per_grid_features takes the samples only after building on hourly rows.
    ridge.STRIDE[6] = 12
    model = ridge.model_fit(axis, builder, points if args.smoke else np.arange(563), 6, args.smoke)
    diagnostic = {
        "historical_sampling_stride_hours": 12,
        "features_built_on_contiguous_hourly_rows": True,
        "probe_feature_max_abs_delta": max_gap,
        "lambda_candidates": ridge.LAMBDAS,
        "smoke": args.smoke,
    }
    if not args.smoke:
        ridge.score(axis, meta, material, 6, model, args.output)
        preds = np.load(args.output / "L6_matched_predictions.npz", allow_pickle=False)
        ref = expected["L6_A1_linear_prediction_deg"][material["L6_valid"]]
        truth = preds["truth_deg"]
        diagnostic["frozen_history_reference_mae"] = float(ridge.circular_error(ref, truth).mean())
        diagnostic["refit_minus_frozen_mae"] = float(
            (ridge.circular_error(preds["clean_history_prediction_deg"], truth)
             - ridge.circular_error(ref, truth)).mean())
    else:
        diagnostic["smoke_fit"] = model[-1]
    (args.output / "feature_axis_verification.json").write_text(
        json.dumps(diagnostic, indent=2), encoding="utf-8")
    print(json.dumps(diagnostic), flush=True)


if __name__ == "__main__":
    main()
