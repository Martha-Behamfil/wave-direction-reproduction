"""Replay the extended / early-stopped same-version-M0 checkpoints with standalone network definitions.

This is a weight-replay check, not a re-training.  Every checkpoint is a plain ``state_dict``
(``best.pt``).  Two kinds of checkpoints are covered by one reference file:

* the final selected checkpoint of each of the 21 runs (seven architectures x seeds 42, 43, 44), stored under
  ``weights/<run_id>/best.pt`` of this bundle.  For a run that was extended from its 16 000-step recovery point
  and whose earlier checkpoint remained the best, this file is byte-identical to the checkpoint handed over in
  an earlier bundle;
* the best checkpoint of the first 16 000 steps of every run that had to be trained from scratch again, stored
  under ``prefix16/<run_id>/best.pt``.  When it is the same checkpoint as the final one, the file is not repeated
  and the reference file says so.

For every checkpoint the script

1. verifies the SHA-256 of the checkpoint and of the frozen input files against the reference file,
2. rebuilds the network from ``model_architectures_r3m0.py`` and loads the weights with ``strict=True``,
3. forwards **one frozen issue at a time** (never several issues merged into one batch) and decodes the
   residual-persistence prediction ``angle = wrap360(anchor + atan2(sin, cos))``:
   - ``frozen_inputs_r3m0.npz``: the first held-out issue (2025-01-01 00:00 UTC, complete 563-point grid),
   - ``frozen_inputs_sample_r3m0.npz``: six fixed issue hours (the first one and the same six as in the two
     earlier rounds), 563 grid points each,
4. compares the replay with the archived reference values.  There are two reference sets, one produced on CPU
   and one produced on the training GPU, both with the same standalone definitions, and additionally with the
   per-issue error totals written by the independent full-window evaluation process (run on the training GPU).

Three things are summarised separately and must not be mixed (this corrects the earlier replay script, whose
overall three-lead flag also required the seven-output diagnostic to pass):

* ``weight integrity``: SHA-256 matches, pure ``state_dict``, strict load, parameter count as expected;
* ``three-lead check`` (the check used in the paper): circular MAE at 1, 3 and 6 h, the number of valid pairs and
  the predicted angles at 1, 3 and 6 h of every frozen issue, within the tolerance, compared with the reference
  of the replay device type;
* ``seven-output check`` (the original diagnostic of the earlier rounds, kept unchanged): the three-lead check plus
  the predicted angles of all seven outputs 1-72 h.  Leads 12-72 h are neither trained nor selected, so their
  angles are unconstrained diagnostics.  Every over-tolerance item of this diagnostic is listed, but it does not
  enter the overall three-lead flag.

The overall three-lead flag is true only if every required checkpoint is covered, every checkpoint passes the
weight-integrity check and every checkpoint passes the three-lead check.

Device handling: a replay on CPU is judged against the CPU reference, a replay on a CUDA device against the
CUDA reference.  The difference to the other reference set is reported as ``cross_device_raw`` and is never
judged: a cross-device difference above the tolerance is a property of floating-point kernels and hardware, not
a training failure.

The default tolerance is 1e-4 deg.  It is a fixed protocol constant and is not meant to be changed.

Expected layout under ``--root`` (default: the parent directory of this file)::

    public_delta/model_architectures_r3m0.py
    public_delta/replay_r3_earlystop21.py         (this file)
    public_delta/frozen_inputs_r3m0.npz
    public_delta/frozen_inputs_sample_r3m0.npz
    public_delta/reference_r3es_runs.json
    public_delta/reference_outputs_r3es.npz
    weights/<run_id>/best.pt                      (21 files)
    prefix16/<run_id>/best.pt                     (only where different from the final checkpoint)

Run from any directory::

    python -I -X utf8 replay_r3_earlystop21.py --root /path/to/bundle --device cpu
    python -I -X utf8 replay_r3_earlystop21.py --root /path/to/bundle --device cuda --out replay_result_cuda.json
    python -I -X utf8 replay_r3_earlystop21.py --root /path/to/bundle --device cpu --only prefix16

Only NumPy and PyTorch are required.  Exit codes: 0 = every required checkpoint passes the weight-integrity and
the three-lead check and the seven-output diagnostic; 1 = the weight-integrity or the three-lead check fails for
at least one checkpoint (or not every required checkpoint was replayed); 2 = nothing was replayed;
3 = integrity and three-lead check pass for every checkpoint but the seven-output diagnostic lists
over-tolerance items (untrained leads 12-72 h).  Do not run Python with ``-O``.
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
K3 = [str(L) for L in SELECTED]
K7 = [str(L) for L in LEADS]
REF_NAME = "reference_r3es_runs.json"
REF_OUT_NAME = "reference_outputs_r3es.npz"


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
    """One forward pass per frozen issue (the grid points of that issue with finite inputs, in grid order), exactly as
    the reference outputs were generated.  Issues are never merged into one batch: float32 kernels can depend on the
    batch shape, and the untrained leads 12-72 h react to such differences.  Returns (out_sc (N,14), pred_deg (N,7))
    as float64 with NaN rows where the inputs are not finite, and the number of used rows."""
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


def compare(per, sets, run, refout, suffix, tol):
    """Compare one replay (dict name -> (out_sc, pred)) with one reference set of ``run``."""
    r = run["reference"][suffix.strip("_")]
    res = {"per_lead_max_abs_angle_diff_deg": {}, "max_abs_out_sc_diff": {}, "over_tolerance_three_lead": [], "over_tolerance_seven_output_diagnostic": []}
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
                if k in K3:
                    ok_pred3 = False
                    res["over_tolerance_three_lead"].append({"set": name, "lead_h": int(k), "metric": "predicted_angle_abs_diff_deg", "value": v})
                else:
                    res["over_tolerance_seven_output_diagnostic"].append({"set": name, "lead_h": int(k), "metric": "predicted_angle_abs_diff_deg (untrained lead)", "value": v})
                ok_pred7 = False
        res["max_abs_out_sc_diff"][name] = {"value": (float(np.abs(out_sc[fo] - ro[fo]).max()) if fo.any() else None), "n_compared": int(fo.sum())}
    ok_mae = True
    rows = [("first_issue", None, r["first_issue_mae_deg"], r["first_issue_n_pairs"])] + \
           [("sample", int(it["issue_idx"]), it["mae"], it["n"]) for it in r["sample_issue_mae"]]
    for kind, t, ref_mae, ref_n in rows:
        tt = int(run["first_issue"]["issue_idx"]) if t is None else t
        for L in SELECTED:
            k = str(L)
            mine = per[tt][k]["mae"]; refv = ref_mae[k]
            if mine is None and refv is None:            # no valid pair at this issue and lead on both sides (truth beyond the data axis)
                d = None; defined = True
            elif mine is None or refv is None:
                d = None; defined = False
            else:
                d = abs(mine - float(refv)); defined = True
            n_ok = per[tt][k]["n"] == int(ref_n[k])
            if not defined:
                ok_mae = False; res["over_tolerance_three_lead"].append({"set": kind, "issue_idx": tt, "lead_h": L, "metric": "circular_MAE_defined_on_one_side_only", "value": [mine, refv]})
            if d is not None and d > tol:
                ok_mae = False; res["over_tolerance_three_lead"].append({"set": kind, "issue_idx": tt, "lead_h": L, "metric": "circular_MAE_abs_diff_deg", "value": d})
            if not n_ok:
                ok_mae = False; res["over_tolerance_three_lead"].append({"set": kind, "issue_idx": tt, "lead_h": L, "metric": "n_pairs", "value": per[tt][k]["n"], "ref": int(ref_n[k])})
    res["mae_and_pair_counts_pass"] = bool(ok_mae)
    res["predicted_angles_1_3_6h_pass"] = bool(ok_pred3)
    res["predicted_angles_all_7_pass"] = bool(ok_pred7)
    res["three_lead_check"] = {"pass": bool(ok_mae and ok_pred3)}
    res["seven_output_check"] = {"pass": bool(ok_mae and ok_pred3 and ok_pred7)}
    return res


def compare_eval_record(per, run, dev, tol):
    """Compare the six sample issues with the per-issue error totals written by the independent full-window evaluation
    process (which ran on the training GPU).  Judged only when the replay device type is CUDA, otherwise reported raw."""
    ev = run.get("eval_per_issue") or []
    judged = bool(dev.startswith("cuda"))
    out = {"eval_device": run.get("eval_device"), "replay_device_type": ("cuda" if dev.startswith("cuda") else "cpu"), "judged": judged,
           "rows": [], "max_abs_mae_diff_1_3_6h": 0.0, "n_all_equal": True, "pass": None}
    worst = 0.0
    for it in ev:
        t = int(it["issue_idx"]); row = {"issue_idx": t, "leads": {}}
        for L in SELECTED:
            k = str(L); mine = per[t][k]["mae"]; ref = it["mae"][k]
            if mine is None and ref is None:
                d = None
            else:
                d = abs(mine - float(ref))
            n_ok = per[t][k]["n"] == int(it["n"][k])
            out["n_all_equal"] &= bool(n_ok)
            if d is not None: worst = max(worst, d)
            row["leads"][k] = {"mae": mine, "eval_mae": ref, "abs_diff": d, "n": per[t][k]["n"], "eval_n": int(it["n"][k]), "n_equal": bool(n_ok)}
        out["rows"].append(row)
    out["max_abs_mae_diff_1_3_6h"] = worst
    if judged: out["pass"] = bool(worst <= tol and out["n_all_equal"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE), help="bundle root containing public_delta/, weights/ and prefix16/")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--tolerance-deg", type=float, default=1e-4, help="tolerance in degrees (protocol constant 1e-4; keep the default)")
    ap.add_argument("--only", default="", help="optional substring filter on run_id or on 'prefix16'")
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
    ref = json.load(open(os.path.join(pd_dir, REF_NAME), encoding="utf-8"))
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
    required = [run for run in ref["runs"] if (not a.only or a.only in run["run_id"] or a.only in run["which"])]
    rows = []; n_int = n_3 = n_7 = n_rep = 0; skipped = []
    for run in required:
        path = os.path.join(a.root, run["weights_path"])
        if not os.path.exists(path):
            skipped.append({"run_id": run["run_id"], "which": run["which"], "reason": "weights file not found"}); continue
        sha_ok = sha256_file(path) == run["best_pt_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        pure = bool(isinstance(state, dict) and len(state) > 0 and all(torch.is_tensor(v) for v in state.values()))
        model = models.build_model(run["arch"], 4 * len(LEADS), 2 * len(LEADS))
        try:
            model.load_state_dict(state, strict=True); strict_ok = True
        except RuntimeError as exc:  # report, do not hide
            strict_ok = False; err = str(exc)[:500]
        n_params = int(sum(p.numel() for p in model.parameters()))
        params_ok = n_params == run["n_params"] == models.EXPECTED_PARAMS[run["arch"]]
        integrity = bool(sha_ok and pure and strict_ok and params_ok)
        n_int += int(integrity); n_rep += 1
        if not integrity:
            rows.append({"run_id": run["run_id"], "which": run["which"], "arch": run["arch"], "seed": run["seed"], "weights_location": run["weights_location"],
                         "error": (None if strict_ok else err), "sha256_match": sha_ok, "best_pt_is_pure_state_dict": pure, "params_match": bool(params_ok), "strict_load": strict_ok,
                         "flags": {"weight_integrity": False, "three_lead_check": False, "seven_output_check": False}, "pass": False})
            print("FAIL %s (%s): weight integrity (sha %s, pure %s, strict %s, params %s)" % (run["run_id"], run["which"], sha_ok, pure, strict_ok, params_ok))
            continue
        model.to(dev).eval()
        out_f, pred_f, nuse = forward(model, fx_first, dev)
        out_s, pred_s, _ = forward(model, fx_sample, dev)
        per = per_issue_mae(pred_f, fx_first); per.update(per_issue_mae(pred_s, fx_sample))
        res = {"run_id": run["run_id"], "which": run["which"], "arch": run["arch"], "seed": run["seed"], "weights_location": run["weights_location"],
               "n_params": n_params, "params_match": bool(params_ok), "sha256_match": bool(sha_ok), "strict_load": True, "best_pt_is_pure_state_dict": pure,
               "n_state_tensors": len(state), "selected_step": run.get("selected_step"), "n_finite_rows_first_issue": nuse,
               "first_issue_mae_deg": {k: per[T0][k]["mae"] for k in K3}, "first_issue_n_pairs": {k: per[T0][k]["n"] for k in K3},
               "first_issue_mae_all_leads_deg": {k: per[T0][k]["mae"] for k in K7}}
        sets = {"first_issue": (out_f, pred_f), "sample": (out_s, pred_s)}
        res["vs_%s_reference" % refdev] = compare(per, sets, run, refout, suffix[refdev], tol)
        c = res["vs_%s_reference" % refdev]
        if other in suffix:
            res["cross_device_raw_vs_%s_reference" % other] = compare(per, sets, run, refout, suffix[other], tol)
        res["vs_eval_per_issue_record"] = compare_eval_record(per, run, dev, tol)
        # ---- three overall flags, accumulated separately: weight integrity / three-lead check / seven-output diagnostic ----
        f3 = bool(c["three_lead_check"]["pass"]); f7 = bool(c["seven_output_check"]["pass"])
        n_3 += int(f3); n_7 += int(f7)
        res["flags"] = {"weight_integrity": True, "three_lead_check": f3, "seven_output_check": f7}
        res["pass"] = bool(f3)
        rows.append(res)
        print("%s %-8s s%d %-8s | SHA %s | strict load, %d tensors, %d params | first issue MAE 1/3/6 h = %s | vs %s reference: weight integrity pass, three-lead %s, seven-output %s | max|dPred| per lead, first issue = %s" % (
            "PASS" if res["pass"] else "FAIL", run["arch"], run["seed"], run["which"], "ok" if sha_ok else "MISMATCH", len(state), n_params,
            " / ".join("%.4f" % res["first_issue_mae_deg"][k] for k in K3), refdev,
            "pass" if f3 else "OVER TOLERANCE", "pass" if f7 else "over tolerance (diagnostic)",
            " / ".join("%.2e" % c["per_lead_max_abs_angle_diff_deg"]["first_issue"][k]["max_abs_angle_diff_deg"] for k in K7)))
    n_req = len(required)
    covered = bool(n_rep == n_req and n_req > 0)
    all_integrity = bool(covered and n_int == n_req)
    all3 = bool(covered and all_integrity and n_3 == n_req)
    all7 = bool(covered and all_integrity and n_7 == n_req)
    over3 = [{"run_id": r["run_id"], "which": r["which"], **o} for r in rows for o in r.get("vs_%s_reference" % refdev, {}).get("over_tolerance_three_lead", [])]
    over7 = [{"run_id": r["run_id"], "which": r["which"], **o} for r in rows for o in r.get("vs_%s_reference" % refdev, {}).get("over_tolerance_seven_output_diagnostic", [])]
    xs = [r["cross_device_raw_vs_%s_reference" % other] for r in rows if "cross_device_raw_vs_%s_reference" % other in r]
    xsum = ({"n_runs": len(xs), "n_within_tolerance_three_lead": sum(1 for c in xs if c["three_lead_check"]["pass"]), "n_within_tolerance_seven_output": sum(1 for c in xs if c["seven_output_check"]["pass"]),
             "max_abs_angle_diff_deg_by_lead": {name: {k: max((c["per_lead_max_abs_angle_diff_deg"][name][k]["max_abs_angle_diff_deg"] or 0.0) for c in xs) for k in K7} for name in ("first_issue", "sample")},
             "max_abs_out_sc_diff": {name: max((c["max_abs_out_sc_diff"][name]["value"] or 0.0) for c in xs) for name in ("first_issue", "sample")},
             "note": "raw difference between this replay and the reference set of the other device type; reported only, not judged"} if xs else None)
    ev_rows = [r["vs_eval_per_issue_record"] for r in rows if "vs_eval_per_issue_record" in r]
    esum = {"judged": bool(refdev == "cuda"), "eval_device": (ref["runs"][0].get("eval_device") if ref["runs"] else None), "n_runs": len(ev_rows),
            "max_abs_mae_diff_1_3_6h": (max(e["max_abs_mae_diff_1_3_6h"] for e in ev_rows) if ev_rows else None), "n_all_equal": bool(all(e["n_all_equal"] for e in ev_rows)) if ev_rows else None,
            "n_pass": sum(1 for e in ev_rows if e["pass"] is True), "note": "difference between this replay and the per-issue error totals of the independent full-window evaluation process; judged only when the replay runs on CUDA (same device type), otherwise raw"}
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": "weight replay of state_dict checkpoints (not re-training)", "tolerance_deg": tol,
           "tolerance_is_protocol_constant": bool(tol == float(ref["tolerance_deg"])), "environment": env, "judged_reference": refdev, "cross_device_reference": other,
           "hardware_and_libraries_vs_judged_reference": hw,
           "checks": {"weight_integrity": "SHA-256 of the checkpoint equals the reference file, pure state_dict, strict load, parameter count",
                      "three_lead_check": "circular MAE, pair count and predicted angles at 1, 3, 6 h of the first issue and of the six sample issues, compared with the reference of the replay device type (the check used in the paper)",
                      "seven_output_check": "three-lead check plus predicted angles of all seven outputs 1-72 h (original diagnostic; leads 12-72 h are untrained); kept unchanged, over-tolerance items listed, not part of the overall three-lead flag",
                      "cross_device_raw": "difference to the reference set of the other device type; reported, never judged",
                      "vs_eval_per_issue_record": esum["note"]},
           "frozen_inputs_sha256": {"first_issue": ref["first_issue"]["sha256"], "sample": ref["sample"]["sha256"]},
           "n_runs_required": n_req, "n_runs_replayed": n_rep, "n_runs_skipped": len(skipped), "skipped": skipped,
           "all_required_models_covered": covered, "all_weights_integrity_pass": all_integrity,
           "all_pass_three_lead": all3, "all_pass_seven_output": all7,
           "n_pass_weight_integrity": n_int, "n_pass_three_lead": n_3, "n_pass_seven_output": n_7,
           "over_tolerance_items_three_lead": over3, "over_tolerance_items_seven_output_diagnostic": over7,
           "vs_eval_per_issue_record_summary": esum, "cross_device_raw_summary": xsum, "rows": rows,
           "summary_rule": "all_pass_three_lead = every required checkpoint replayed AND weight integrity passes for all AND three-lead check passes for all; the seven-output diagnostic is summarised separately",
           "seconds": round(time.time() - t_start, 1)}
    outp = a.out or os.path.join(a.root, "replay_result_%s.json" % refdev)
    if not os.path.isabs(outp):
        outp = os.path.join(os.getcwd(), outp)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("%s | %d/%d required checkpoints replayed | weight integrity %d/%d | three-lead check %d/%d | seven-output diagnostic %d/%d | over-tolerance items: three-lead %d, seven-output diagnostic %d | vs evaluation per-issue record: max MAE diff %s | %s" % (
        "ALL PASS" if (all3 and all7) else ("THREE-LEAD PASS, SEVEN-OUTPUT DIAGNOSTIC OVER TOLERANCE" if all3 else "CHECK FAILED"),
        n_rep, n_req, n_int, n_req, n_3, n_req, n_7, n_req, len(over3), len(over7), ("%.2e" % esum["max_abs_mae_diff_1_3_6h"]) if esum["max_abs_mae_diff_1_3_6h"] is not None else "n/a", outp))
    raise SystemExit(0 if (all3 and all7) else (3 if all3 else (2 if n_rep == 0 else 1)))


if __name__ == "__main__":
    main()
