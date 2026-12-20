"""Replay the same-version-M0 short-lead checkpoints with standalone network definitions.

This is a weight-replay check, not a re-training.  Every checkpoint is a plain ``state_dict``
(``best.pt``).  Two sets of checkpoints are covered by one reference file:

* twelve checkpoints of this round (DLinear / PatchTST / BiLSTM / LSTM x seeds 42, 43, 44), stored
  under ``weights/<run_id>/best.pt`` of this bundle;
* nine checkpoints of the earlier round (GRU / iTransformer / TCN x seeds 42, 43, 44), already
  handed over in the earlier bundle.  They are not repeated here; pass their folder with
  ``--external-weights <dir>`` (containing ``<run_id>/best.pt``) to replay them as well.

For every checkpoint the script

1. verifies the SHA-256 of ``best.pt`` and of the frozen input files against the reference file,
2. rebuilds the network from ``model_architectures_r3m0.py`` and loads the weights with ``strict=True``,
3. runs the network on two frozen input sets and decodes the residual-persistence prediction
   ``angle = wrap360(anchor + atan2(sin, cos))``:
   - ``frozen_inputs_r3m0.npz``: the first held-out issue (2025-01-01 00:00 UTC, complete 563-point grid),
   - ``frozen_inputs_sample_r3m0.npz``: six fixed issue hours (the first one and the same six as in the
     earlier round), 563 grid points each,
4. compares the replay with the archived reference values.  There are two reference sets, one produced
   on CPU and one produced on the training GPU, both with the same standalone definitions.

Two different checks are reported and must not be confused:

* ``three_lead_check`` (the check used in the paper): circular MAE at 1, 3 and 6 h of every frozen
  issue, the number of valid pairs, and the predicted angles at 1, 3 and 6 h, all within the tolerance.
* ``seven_output_check`` (the original diagnostic of the earlier round): the three-lead check plus the
  predicted angles of all seven outputs (1, 3, 6, 12, 24, 48, 72 h).  Leads 12-72 h are neither trained
  nor selected, so their angles are unconstrained diagnostics.  This check is kept unchanged and every
  over-tolerance item is listed.

Device handling: a replay on CPU is judged against the CPU reference, a replay on a CUDA device against
the CUDA reference.  The difference to the other reference set is reported as ``cross_device_raw`` and
is never judged: a cross-device difference above the tolerance is a property of floating-point kernels
and hardware, not a training failure.

The default tolerance is 1e-4 deg.  It is a fixed protocol constant and is not meant to be changed.

Expected layout under ``--root`` (default: the parent directory of this file)::

    public_delta/model_architectures_r3m0.py
    public_delta/replay_r3_m0matched12.py        (this file)
    public_delta/frozen_inputs_r3m0.npz
    public_delta/frozen_inputs_sample_r3m0.npz
    public_delta/reference_r3m0_21runs.json
    public_delta/reference_outputs_r3m0_21runs.npz
    weights/<run_id>/best.pt                     (twelve files)

Run from any directory::

    python -I -X utf8 replay_r3_m0matched12.py --root /path/to/bundle --device cpu
    python -I -X utf8 replay_r3_m0matched12.py --root /path/to/bundle --device cuda --out replay_result_cuda.json
    python -I -X utf8 replay_r3_m0matched12.py --root /path/to/bundle --device cpu --external-weights /path/to/earlier-bundle/weights --only-external

Only NumPy and PyTorch are required.  Exit code 0: every replayed checkpoint passes the
``seven_output_check`` against the reference of its own device type.  Exit code 1: at least one judged
check is above the tolerance (see ``over_tolerance_items``).  Exit code 2: nothing was replayed.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch

torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_architectures_r3m0 as models  # noqa: E402

LEADS = [1, 3, 6, 12, 24, 48, 72]
SELECTED = [1, 3, 6]
K7 = [str(L) for L in LEADS]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def circ(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)


def environment(device):
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
           "machine": platform.machine(), "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
           "float32_matmul_precision": torch.get_float32_matmul_precision(), "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
           "device": device}
    if device.startswith("cuda"):
        env.update({"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
                    "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32), "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                    "cudnn_benchmark": bool(torch.backends.cudnn.benchmark), "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                    "matmul_allow_fp16_reduced_precision_reduction": bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                    "matmul_allow_bf16_reduced_precision_reduction": bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)})
    return env


def load_frozen(pd_dir, name, expected_sha):
    path = os.path.join(pd_dir, name)
    if sha256_file(path) != expected_sha:
        raise SystemExit("%s does not match the reference file" % name)
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def forward(model, fx, device):
    """One forward pass per frozen issue (the 563 grid points of that issue, finite rows only), exactly as the reference
    outputs were generated.  Return (out_sc (N,14), pred_deg (N,7)) as float64 with NaN rows where the inputs are not
    finite, and the number of used rows.  Several issues must not be merged into one batch: float32 kernels can depend
    on the batch shape, and the 12-72 h outputs are untrained and react to such differences."""
    issue = np.asarray(fx["issue_idx"], np.int64)
    finite = np.isfinite(fx["hist"]).all(axis=(1, 2)) & np.isfinite(fx["aux"]).all(axis=1) & np.isfinite(fx["target"]).all(axis=1)
    anchor = np.asarray(fx["anchor_direction"], np.float64)
    out_sc = np.full((len(issue), 14), np.nan)
    pred = np.full((len(issue), len(LEADS)), np.nan)
    for t in np.unique(issue).tolist():
        use = np.flatnonzero((issue == t) & finite)
        with torch.inference_mode():
            out = model(torch.as_tensor(np.ascontiguousarray(fx["hist"][use]), device=device),
                        torch.as_tensor(np.ascontiguousarray(fx["aux"][use]), device=device),
                        torch.as_tensor(np.ascontiguousarray(fx["pt"][use]), dtype=torch.long, device=device),
                        torch.as_tensor(np.ascontiguousarray(fx["target"][use]), device=device)).double().cpu().numpy()
        out_sc[use] = out
        pred[use] = (anchor[use, None] + np.degrees(np.arctan2(out[:, 0::2], out[:, 1::2]))) % 360.0
    return out_sc, pred, int(finite.sum())


def per_issue_mae(pred, fx):
    """Circular MAE and number of valid pairs for every issue and every lead."""
    issue = np.asarray(fx["issue_idx"], np.int64)
    valid = np.asarray(fx["valid"], bool)
    truth = np.asarray(fx["truth"], np.float64)
    res = {}
    for t in np.unique(issue).tolist():
        rows = np.flatnonzero(issue == t)
        res[int(t)] = {}
        for j, L in enumerate(LEADS):
            m = valid[rows, j] & np.isfinite(pred[rows, j])
            res[int(t)][str(L)] = {"mae": (float(circ(pred[rows][m, j], truth[rows][m, j]).mean()) if m.any() else None), "n": int(m.sum())}
    return res


def compare(per, sets, run, refout, suffix, tol, t0):
    """Compare one replay (dict name -> (out_sc, pred)) with one reference set of ``run``."""
    r = run["reference"][suffix.strip("_")]
    res = {"per_lead_max_abs_angle_diff_deg": {}, "max_abs_out_sc_diff": {}, "over_tolerance_items": []}
    ok_pred3 = ok_pred7 = True
    for name, (out_sc, pred) in sets.items():
        stem = run["run_id"] + ("__" if name == "first_issue" else "__sample_")
        rp = np.asarray(refout[stem + "pred_deg" + suffix], np.float64)
        ro = np.asarray(refout[stem + "out_sc" + suffix], np.float64)
        fd = np.isfinite(rp) & np.isfinite(pred); fo = np.isfinite(ro) & np.isfinite(out_sc)
        res["per_lead_max_abs_angle_diff_deg"][name] = {}
        for j, k in enumerate(K7):
            m = fd[:, j]
            v = float(circ(pred[m, j], rp[m, j]).max()) if m.any() else None
            res["per_lead_max_abs_angle_diff_deg"][name][k] = {"max_abs_angle_diff_deg": v, "n_compared": int(m.sum())}
            if v is None or v > tol:
                ok_pred7 = False
                if k in [str(L) for L in SELECTED]:
                    ok_pred3 = False
                    res["over_tolerance_items"].append({"set": name, "lead_h": int(k), "metric": "predicted_angle_abs_diff_deg", "value": v})
                else:
                    res["over_tolerance_items"].append({"set": name, "lead_h": int(k), "metric": "predicted_angle_abs_diff_deg (seven-output diagnostic, untrained lead)", "value": v})
        res["max_abs_out_sc_diff"][name] = {"value": (float(np.abs(out_sc[fo] - ro[fo]).max()) if fo.any() else None), "n_compared": int(fo.sum())}
    ok_mae = True; mae_rows = []
    items = [("first_issue", t0, r["first_issue_mae_deg"], r["first_issue_n_pairs"])] + \
            [("sample", int(it["issue_idx"]), it, {str(L): it["n_" + str(L)] for L in SELECTED}) for it in r["sample_issue_mae_deg"]]
    for kind, t, ref_mae, ref_n in items:
        row = {"set": kind, "issue_idx": t, "leads": {}}
        for L in SELECTED:
            k = str(L)
            mine = per[t][k]["mae"]; refv = ref_mae[k]
            if mine is None and refv is None:            # no valid pair at this issue and lead on both sides (truth beyond the data axis)
                d = None; defined = True
            elif mine is None or refv is None:
                d = None; defined = False
            else:
                d = abs(mine - float(refv)); defined = True
            n_ok = per[t][k]["n"] == int(ref_n[k])
            row["leads"][k] = {"mae": mine, "ref_mae": refv, "abs_diff": d, "n": per[t][k]["n"], "ref_n": int(ref_n[k]), "n_equal": bool(n_ok)}
            if not defined:
                ok_mae = False; res["over_tolerance_items"].append({"set": kind, "issue_idx": t, "lead_h": L, "metric": "circular_MAE_defined_on_one_side_only", "value": [mine, refv]})
            if d is not None and d > tol:
                ok_mae = False; res["over_tolerance_items"].append({"set": kind, "issue_idx": t, "lead_h": L, "metric": "circular_MAE_abs_diff_deg", "value": d})
            if not n_ok:
                ok_mae = False; res["over_tolerance_items"].append({"set": kind, "issue_idx": t, "lead_h": L, "metric": "n_pairs", "value": per[t][k]["n"], "ref": int(ref_n[k])})
        mae_rows.append(row)
    res["three_lead_check"] = {"pass": bool(ok_mae and ok_pred3), "mae_and_pair_counts_pass": bool(ok_mae), "predicted_angles_1_3_6h_pass": bool(ok_pred3), "mae": mae_rows}
    res["seven_output_check"] = {"pass": bool(ok_mae and ok_pred3 and ok_pred7), "all_seven_predicted_angles_pass": bool(ok_pred7)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE), help="bundle root containing public_delta/ and weights/")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--tolerance-deg", type=float, default=1e-4, help="tolerance in degrees (protocol constant 1e-4; keep the default)")
    ap.add_argument("--only", default="", help="optional substring filter on run_id")
    ap.add_argument("--only-external", action="store_true", help="replay only the nine checkpoints of the earlier round (needs --external-weights)")
    ap.add_argument("--external-weights", default="", help="folder with <run_id>/best.pt of the nine earlier-round checkpoints")
    ap.add_argument("--out", default="", help="output JSON (default: <root>/replay_result_<device>.json)")
    a = ap.parse_args()
    assert __debug__, "do not run Python with -O"
    t_start = time.time()
    dev = a.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    env = environment(dev)
    refdev = "cuda" if dev.startswith("cuda") else "cpu"          # judged reference: same device type
    other = "cpu" if refdev == "cuda" else "cuda"
    pd_dir = os.path.join(a.root, "public_delta")
    ref = json.load(open(os.path.join(pd_dir, "reference_r3m0_21runs.json"), encoding="utf-8"))
    tol = a.tolerance_deg
    if tol != float(ref["tolerance_deg"]):
        print("WARNING: --tolerance-deg %r differs from the protocol constant %r in the reference file" % (tol, ref["tolerance_deg"]))
    fx_first = load_frozen(pd_dir, ref["first_issue"]["file"], ref["first_issue"]["sha256"])
    fx_sample = load_frozen(pd_dir, ref["sample"]["file"], ref["sample"]["sha256"])
    if sha256_file(os.path.join(pd_dir, ref["reference_outputs"]["file"])) != ref["reference_outputs"]["sha256"]:
        raise SystemExit("reference outputs do not match the reference file")
    refout = np.load(os.path.join(pd_dir, ref["reference_outputs"]["file"]), allow_pickle=False)
    suffix = ref["reference_outputs"]["key_suffix"]
    if refdev not in suffix:
        raise SystemExit("the reference file has no %s reference outputs" % refdev)
    renv = ref["reference_environments"]
    hw = {"gpu_name_equal": (env.get("gpu") == renv[refdev].get("gpu")) if refdev == "cuda" else None,
          "torch_equal": env["torch"] == renv[refdev]["torch"], "numpy_equal": env["numpy"] == renv[refdev]["numpy"], "python_equal": env["python"] == renv[refdev]["python"],
          "platform_equal": env["platform"] == renv[refdev]["platform"], "cpu_threads_equal": env["cpu_threads"] == renv[refdev]["cpu_threads"]}
    hw["same_hardware_and_libraries"] = bool(all(v is not False for v in hw.values()))
    T0 = int(ref["first_issue"]["issue_idx"])
    use0 = np.isfinite(fx_first["hist"]).all(axis=(1, 2)) & np.isfinite(fx_first["aux"]).all(axis=1) & np.isfinite(fx_first["target"]).all(axis=1)
    print("frozen inputs: first issue_idx=%d (%s), %d rows, %d with finite inputs | sample issues %s, %d rows" % (
        T0, ref["first_issue"]["issue_utc"], len(fx_first["issue_idx"]), int(use0.sum()), ref["sample"]["issue_idx"], len(fx_sample["issue_idx"])))
    print("environment: %s" % json.dumps(env, sort_keys=True))
    print("judged against the %s reference (produced with %s); hardware/library match: %s" % (
        refdev, json.dumps({k: renv[refdev].get(k) for k in ("gpu", "torch", "numpy", "python", "platform")}), hw["same_hardware_and_libraries"]))
    rows = []; all7 = True; all3 = True; n_rep = 0; skipped = []
    for run in ref["runs"]:
        if a.only and a.only not in run["run_id"]:
            continue
        ext = run["weights_location"] == "external"
        if a.only_external and not ext:
            continue
        if ext and not a.external_weights:
            skipped.append({"run_id": run["run_id"], "reason": "external weights not provided (use --external-weights)"}); continue
        path = os.path.join(a.external_weights if ext else os.path.join(a.root, "weights"), run["run_id"], "best.pt")
        if not os.path.exists(path):
            skipped.append({"run_id": run["run_id"], "reason": "weights file not found"}); continue
        sha_ok = sha256_file(path) == run["best_pt_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        pure = bool(isinstance(state, dict) and len(state) > 0 and all(torch.is_tensor(v) for v in state.values()))
        model = models.build_model(run["arch"], 4 * len(LEADS), 2 * len(LEADS))
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:  # report, do not hide
            all7 = all3 = False; n_rep += 1
            rows.append({"run_id": run["run_id"], "weights_location": run["weights_location"], "error": str(exc)[:500], "sha256_match": sha_ok, "pass": False})
            print("FAIL %s: %s" % (run["run_id"], str(exc)[:200]))
            continue
        model.to(dev).eval()
        n_params = int(sum(p.numel() for p in model.parameters()))
        params_ok = n_params == run["n_params"] == models.EXPECTED_PARAMS[run["arch"]]
        out_f, pred_f, nuse = forward(model, fx_first, dev)
        out_s, pred_s, _ = forward(model, fx_sample, dev)
        per = per_issue_mae(pred_f, fx_first); per.update(per_issue_mae(pred_s, fx_sample))
        res = {"run_id": run["run_id"], "arch": run["arch"], "seed": run["seed"], "exp_version": run["exp_version"], "weights_location": run["weights_location"],
               "n_params": n_params, "params_match": bool(params_ok), "sha256_match": bool(sha_ok), "strict_load": True, "best_pt_is_pure_state_dict": pure,
               "n_state_tensors": len(state), "selected_step": run.get("best_step"), "n_finite_rows_first_issue": nuse,
               "first_issue_mae_deg": {k: per[T0][k]["mae"] for k in [str(L) for L in SELECTED]}, "first_issue_n_pairs": {k: per[T0][k]["n"] for k in [str(L) for L in SELECTED]},
               "first_issue_mae_all_leads_deg": {k: per[T0][k]["mae"] for k in K7}}
        ok = sha_ok and params_ok and pure
        sets = {"first_issue": (out_f, pred_f), "sample": (out_s, pred_s)}
        res["vs_%s_reference" % refdev] = compare(per, sets, run, refout, suffix[refdev], tol, T0)
        c = res["vs_%s_reference" % refdev]
        ok &= bool(c["seven_output_check"]["pass"]); all3 &= bool(c["three_lead_check"]["pass"]); all7 &= bool(c["seven_output_check"]["pass"])
        if other in suffix:
            res["cross_device_raw_vs_%s_reference" % other] = compare(per, sets, run, refout, suffix[other], tol, T0)
        res["pass"] = bool(ok); all7 &= bool(ok); all3 &= bool(ok); n_rep += 1
        rows.append(res)
        print("%s %-8s s%d | SHA %s | strict load, %d tensors, %d params | first issue MAE 1/3/6 h = %s | vs %s reference: three-lead %s, seven-output %s | max|dPred| per lead, first issue = %s" % (
            "PASS" if res["pass"] else "FAIL", run["arch"], run["seed"], "ok" if sha_ok else "MISMATCH", len(state), n_params,
            " / ".join("%.4f" % res["first_issue_mae_deg"][k] for k in [str(L) for L in SELECTED]), refdev,
            "pass" if c["three_lead_check"]["pass"] else "OVER TOLERANCE", "pass" if c["seven_output_check"]["pass"] else "OVER TOLERANCE",
            " / ".join("%.2e" % c["per_lead_max_abs_angle_diff_deg"]["first_issue"][k]["max_abs_angle_diff_deg"] for k in K7)))
    over = [{"run_id": r["run_id"], "weights_location": r.get("weights_location"), **o} for r in rows for o in r.get("vs_%s_reference" % refdev, {}).get("over_tolerance_items", [])]
    xs = [r["cross_device_raw_vs_%s_reference" % other] for r in rows if "cross_device_raw_vs_%s_reference" % other in r]
    xsum = ({"n_runs": len(xs), "n_within_tolerance_three_lead": sum(1 for c in xs if c["three_lead_check"]["pass"]), "n_within_tolerance_seven_output": sum(1 for c in xs if c["seven_output_check"]["pass"]),
             "max_abs_angle_diff_deg_by_lead": {name: {k: max((c["per_lead_max_abs_angle_diff_deg"][name][k]["max_abs_angle_diff_deg"] or 0.0) for c in xs) for k in K7} for name in ("first_issue", "sample")},
             "max_abs_out_sc_diff": {name: max((c["max_abs_out_sc_diff"][name]["value"] or 0.0) for c in xs) for name in ("first_issue", "sample")},
             "note": "raw difference between this replay and the reference set of the other device type; reported only, not judged"} if xs else None)
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": "weight replay of state_dict checkpoints (not re-training)", "tolerance_deg": tol,
           "tolerance_is_protocol_constant": bool(tol == float(ref["tolerance_deg"])), "environment": env, "judged_reference": refdev, "cross_device_reference": other,
           "hardware_and_libraries_vs_judged_reference": hw,
           "checks": {"three_lead_check": "circular MAE, pair count and predicted angles at 1, 3, 6 h of the first issue and of the six sample issues (the check used in the paper)",
                      "seven_output_check": "three-lead check plus predicted angles of all seven outputs 1-72 h (original diagnostic; leads 12-72 h are untrained outputs); kept unchanged, over-tolerance items listed",
                      "cross_device_raw": "difference to the reference set of the other device type; reported, never judged"},
           "frozen_inputs_sha256": {"first_issue": ref["first_issue"]["sha256"], "sample": ref["sample"]["sha256"]},
           "n_runs_replayed": n_rep, "n_runs_skipped": len(skipped), "skipped": skipped, "all_pass_seven_output": bool(n_rep > 0 and all7),
           "all_pass_three_lead": bool(n_rep > 0 and all3),
           "n_pass_seven_output": sum(1 for r in rows if r.get("vs_%s_reference" % refdev, {}).get("seven_output_check", {}).get("pass")),
           "n_pass_three_lead": sum(1 for r in rows if r.get("vs_%s_reference" % refdev, {}).get("three_lead_check", {}).get("pass")),
           "over_tolerance_items": over, "rows": rows, "cross_device_raw_summary": xsum, "seconds": round(time.time() - t_start, 1)}
    outp = a.out or os.path.join(a.root, "replay_result_%s.json" % refdev)
    if not os.path.isabs(outp):
        outp = os.path.join(os.getcwd(), outp)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("%s | %d replayed, %d skipped | three-lead check %d/%d pass | seven-output check %d/%d pass | over-tolerance items (judged): %d | %s" % (
        "ALL PASS" if out["all_pass_seven_output"] else "SOME CHECKS OVER TOLERANCE", n_rep, len(skipped),
        out["n_pass_three_lead"], n_rep, out["n_pass_seven_output"], n_rep, len(over), outp))
    raise SystemExit(0 if out["all_pass_seven_output"] else (2 if n_rep == 0 else 1))


if __name__ == "__main__":
    main()
