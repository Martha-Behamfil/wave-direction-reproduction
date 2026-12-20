"""Replay the nine same-version-M0 short-lead checkpoints (GRU / iTransformer / TCN x seeds 42, 43, 44).

This is a weight-replay check, not a re-training.  Every checkpoint is a plain ``state_dict``
(``weights/<run_id>/best.pt``).  The script

1. verifies the SHA-256 of every ``best.pt`` and of the frozen input files against ``reference_r3m0.json``,
2. rebuilds the network from ``model_architectures_r3m0.py`` and loads the weights with ``strict=True``,
3. runs the network on two frozen input sets and decodes the residual-persistence prediction
   ``angle = wrap360(anchor + atan2(sin, cos))``:
   - ``frozen_inputs_r3m0.npz``: the first held-out issue (2025-01-01 00:00 UTC, complete 563-point grid),
   - ``frozen_inputs_sample_r3m0.npz``: a small deterministic sample of six issue hours (first, evenly
     spaced, last), 563 grid points each,
4. compares the circular MAE at 1, 3 and 6 h of every issue, the number of valid pairs and the
   predicted angles with the archived reference values.

All M0-derived inputs in the frozen files (auxiliary columns 279-302 and the M0 sin/cos
conditioners) already use the 2001-2023 M0 table, i.e. they are exactly the inputs the nine
checkpoints were trained and evaluated with.

Expected layout under ``--root`` (default: the parent directory of this file):

    public_delta/model_architectures_r3m0.py
    public_delta/replay_r3_m0matched9.py        (this file)
    public_delta/frozen_inputs_r3m0.npz
    public_delta/frozen_inputs_sample_r3m0.npz
    public_delta/reference_r3m0.json
    public_delta/reference_outputs_r3m0.npz
    weights/<run_id>/best.pt                    (nine files)

Run from any directory::

    python replay_r3_m0matched9.py --root /path/to/bundle --device cpu

Only NumPy and PyTorch are required.  The original ERA5 archives, the feature cache and the
experiment's private source tree are not needed.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_architectures_r3m0 as models  # noqa: E402

LEADS = [1, 3, 6, 12, 24, 48, 72]
SELECTED = [1, 3, 6]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def circ(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)


def load_frozen(pd_dir, name, expected_sha):
    path = os.path.join(pd_dir, name)
    if sha256_file(path) != expected_sha:
        raise SystemExit("%s does not match reference_r3m0.json" % name)
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def evaluate_set(model, fx, ref_pred, device):
    """Forward the frozen rows, decode, and return per-issue MAE / pair counts and the largest angular
    difference to the archived reference predictions."""
    hist = torch.as_tensor(np.ascontiguousarray(fx["hist"]), device=device)
    aux = torch.as_tensor(np.ascontiguousarray(fx["aux"]), device=device)
    tf = torch.as_tensor(np.ascontiguousarray(fx["target"]), device=device)
    pt = torch.as_tensor(np.ascontiguousarray(fx["pt"]), dtype=torch.long, device=device)
    anchor = np.asarray(fx["anchor_direction"], np.float64)
    truth = np.asarray(fx["truth"], np.float64)
    valid = np.asarray(fx["valid"], bool)
    issue = np.asarray(fx["issue_idx"], np.int64)
    use = np.flatnonzero(np.isfinite(fx["hist"]).all(axis=(1, 2)) & np.isfinite(fx["aux"]).all(axis=1) & np.isfinite(fx["target"]).all(axis=1))
    with torch.inference_mode():
        out = model(hist[use], aux[use], pt[use], tf[use]).double().cpu().numpy()
    pred = np.full((len(issue), len(LEADS)), np.nan)
    pred[use] = (anchor[use, None] + np.degrees(np.arctan2(out[:, 0::2], out[:, 1::2]))) % 360.0
    per_issue = {}
    for t in np.unique(issue).tolist():
        rows = np.flatnonzero(issue == t)
        res = {}
        for L in SELECTED:
            j = LEADS.index(L)
            m = valid[rows, j] & np.isfinite(pred[rows, j])
            res[str(L)] = {"mae": (float(circ(pred[rows][m, j], truth[rows][m, j]).mean()) if m.any() else None), "n": int(m.sum())}
        per_issue[int(t)] = res
    ref_pred = np.asarray(ref_pred, np.float64)
    fd = np.isfinite(ref_pred) & np.isfinite(pred)
    max_dpred = float(np.abs(circ(pred[fd], ref_pred[fd])).max()) if fd.any() else None
    return per_issue, max_dpred, int(len(use))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE), help="bundle root containing public_delta/ and weights/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tolerance-deg", type=float, default=1e-4, help="tolerance on replayed circular MAE and predicted angles")
    ap.add_argument("--only", default="", help="optional substring filter on run_id")
    ap.add_argument("--out", default="", help="output JSON (default: <root>/replay_result.json)")
    a = ap.parse_args()
    t0 = time.time()
    pd_dir = os.path.join(a.root, "public_delta")
    ref = json.load(open(os.path.join(pd_dir, "reference_r3m0.json"), encoding="utf-8"))
    fx_first = load_frozen(pd_dir, ref["first_issue"]["file"], ref["first_issue"]["sha256"])
    fx_sample = load_frozen(pd_dir, ref["sample"]["file"], ref["sample"]["sha256"])
    refout = np.load(os.path.join(pd_dir, "reference_outputs_r3m0.npz"), allow_pickle=False)
    T0 = int(ref["first_issue"]["issue_idx"])
    print("frozen inputs: first issue_idx=%d (%s), %d rows, %d with finite inputs | sample issues %s, %d rows" % (
        T0, ref["first_issue"]["issue_utc"], len(fx_first["issue_idx"]),
        int((np.isfinite(fx_first["hist"]).all(axis=(1, 2)) & np.isfinite(fx_first["aux"]).all(axis=1) & np.isfinite(fx_first["target"]).all(axis=1)).sum()),
        ref["sample"]["issue_idx"], len(fx_sample["issue_idx"])))
    print("torch %s | device %s | numpy %s | python %s" % (torch.__version__, a.device, np.__version__, sys.version.split()[0]))
    rows = []
    all_ok = True
    for run in ref["runs"]:
        if a.only and a.only not in run["run_id"]:
            continue
        path = os.path.join(a.root, "weights", run["run_id"], "best.pt")
        digest = sha256_file(path)
        sha_ok = digest == run["best_pt_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = models.build_model(run["arch"], 4 * len(LEADS), 2 * len(LEADS))
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:  # report, do not hide
            all_ok = False
            rows.append({"run_id": run["run_id"], "error": str(exc)[:500], "sha256_match": sha_ok})
            print("FAIL %s: %s" % (run["run_id"], str(exc)[:200]))
            continue
        model.to(a.device).eval()
        n_params = int(sum(p.numel() for p in model.parameters()))
        params_ok = n_params == run["n_params"] == models.EXPECTED_PARAMS[run["arch"]]
        ok = sha_ok and params_ok
        res = {"run_id": run["run_id"], "arch": run["arch"], "seed": run["seed"], "n_params": n_params, "params_match": bool(params_ok),
               "sha256_match": bool(sha_ok), "strict_load": True, "n_state_tensors": len(state), "selected_step": run.get("best_step")}
        # ---- first held-out issue ----
        per, dpred, nuse = evaluate_set(model, fx_first, refout[run["run_id"] + "__pred_deg"], a.device)
        res["max_abs_pred_diff_vs_reference_deg"] = dpred
        ok &= bool(dpred is not None and dpred <= a.tolerance_deg)
        for L in SELECTED:
            k = str(L)
            mae = per[T0][k]["mae"]
            ref_mae = float(run["first_issue_mae_deg"][k])
            d = abs(mae - ref_mae)
            ok &= bool(d <= a.tolerance_deg and per[T0][k]["n"] == int(run["first_issue_n_pairs"][k]))
            res["mae_%dh_deg" % L] = mae
            res["ref_mae_%dh_deg" % L] = ref_mae
            res["abs_diff_%dh_deg" % L] = d
            res["n_pairs_%dh" % L] = per[T0][k]["n"]
        # ---- six-issue sample ----
        per_s, dpred_s, _ = evaluate_set(model, fx_sample, refout[run["run_id"] + "__sample_pred_deg"], a.device)
        s_max = 0.0
        s_rows = []
        for item in run["sample_issue_mae_deg"]:
            t = int(item["issue_idx"])
            r_ = {"issue_idx": t}
            for L in SELECTED:
                k = str(L)
                mine = per_s[t][k]["mae"]
                if item[k] is None:
                    r_[k] = None
                    continue
                d = abs(mine - float(item[k]))
                s_max = max(s_max, d)
                ok &= bool(d <= a.tolerance_deg and per_s[t][k]["n"] == int(item["n_" + k]))
                r_[k] = {"mae": mine, "ref": float(item[k]), "abs_diff": d, "n": per_s[t][k]["n"]}
            s_rows.append(r_)
        res["sample_max_abs_mae_diff_deg"] = s_max
        res["sample_max_abs_pred_diff_vs_reference_deg"] = dpred_s
        res["sample_rows"] = s_rows
        ok &= bool(dpred_s is not None and dpred_s <= a.tolerance_deg)
        res["pass"] = bool(ok)
        all_ok &= bool(ok)
        rows.append(res)
        print("%s %-6s s%d | SHA %s | strict load, %d tensors, %d params | first issue MAE 1/3/6 h = %.4f / %.4f / %.4f (ref %.4f / %.4f / %.4f) | max|dpred| first = %s, sample = %s, max|dMAE| sample = %s | %s" % (
            "PASS" if ok else "FAIL", run["arch"], run["seed"], "ok" if sha_ok else "MISMATCH", len(state), n_params,
            res["mae_1h_deg"], res["mae_3h_deg"], res["mae_6h_deg"], res["ref_mae_1h_deg"], res["ref_mae_3h_deg"], res["ref_mae_6h_deg"],
            ("%.3e" % dpred) if dpred is not None else "n/a", ("%.3e" % dpred_s) if dpred_s is not None else "n/a", "%.3e" % s_max, run["run_id"]))
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": a.device, "torch": torch.__version__, "numpy": np.__version__,
           "python": sys.version.split()[0], "tolerance_deg": a.tolerance_deg,
           "frozen_inputs_sha256": {"first_issue": ref["first_issue"]["sha256"], "sample": ref["sample"]["sha256"]},
           "mode": "weight replay of state_dict checkpoints (not re-training)", "n_runs": len(rows), "all_pass": bool(all_ok), "rows": rows,
           "seconds": round(time.time() - t0, 1)}
    outp = a.out or os.path.join(a.root, "replay_result.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED", "| %d runs | %.1f s | %s" % (len(rows), out["seconds"], outp))
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
