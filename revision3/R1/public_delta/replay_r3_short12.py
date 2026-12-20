"""Replay the twelve persistence-residual short-lead checkpoints (TCN / BiLSTM / GRU / LSTM x seeds 42, 43, 44).

This is a weight-replay check, not a re-training.  Every checkpoint is a plain ``state_dict``
(``weights/<run_id>/best.pt``).  The script

1. verifies the SHA-256 of each ``best.pt`` against ``reference_r3.json``,
2. rebuilds the network from ``model_architectures_r3.py`` and loads the weights with ``strict=True``,
3. runs the network on the frozen inputs of the first held-out issue (2025-01-01 00:00 UTC,
   complete 563-point ocean grid), decodes the residual-persistence prediction
   ``angle = wrap360(anchor + atan2(sin, cos))`` and
4. compares the circular MAE at 1, 3 and 6 h, and the predicted angles, with the archived
   reference values.

Expected layout under ``--root`` (default: the parent directory of this file):

    public_delta/model_architectures_r3.py
    public_delta/replay_r3_short12.py          (this file)
    public_delta/frozen_inputs_r3.npz
    public_delta/reference_r3.json
    public_delta/reference_outputs_r3.npz
    weights/<run_id>/best.pt                    (twelve files)

Run from any directory::

    python replay_r3_short12.py --root /path/to/bundle --device cpu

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
import model_architectures_r3 as models  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE), help="bundle root containing public_delta/ and weights/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tolerance-deg", type=float, default=1e-4, help="tolerance on the replayed circular MAE")
    ap.add_argument("--only", default="", help="optional substring filter on run_id")
    ap.add_argument("--out", default="", help="output JSON (default: <root>/replay_result.json)")
    a = ap.parse_args()
    t0 = time.time()
    pd_dir = os.path.join(a.root, "public_delta")
    fx = np.load(os.path.join(pd_dir, "frozen_inputs_r3.npz"), allow_pickle=False)
    ref = json.load(open(os.path.join(pd_dir, "reference_r3.json"), encoding="utf-8"))
    refout = np.load(os.path.join(pd_dir, "reference_outputs_r3.npz"), allow_pickle=False)
    if sha256_file(os.path.join(pd_dir, "frozen_inputs_r3.npz")) != ref["frozen_inputs_sha256"]:
        raise SystemExit("frozen_inputs_r3.npz does not match reference_r3.json")
    h = torch.as_tensor(np.ascontiguousarray(fx["hist"]), device=a.device)
    aux = torch.as_tensor(np.ascontiguousarray(fx["aux"]), device=a.device)
    tf = torch.as_tensor(np.ascontiguousarray(fx["target"]), device=a.device)
    pt = torch.as_tensor(np.arange(h.shape[0]), dtype=torch.long, device=a.device)
    anchor = np.asarray(fx["anchor_direction"], np.float64)
    truth = np.asarray(fx["truth"], np.float64)
    valid = np.asarray(fx["valid"], bool)
    use = np.flatnonzero(np.isfinite(fx["hist"]).all(axis=(1, 2)) & np.isfinite(fx["aux"]).all(axis=1) & np.isfinite(fx["target"]).all(axis=1))
    print("frozen inputs: issue_idx=%d (%s), %d grid points, %d with finite inputs" % (int(fx["issue_idx"]), str(fx["issue_utc"]), h.shape[0], len(use)))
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
        missing, unexpected = [], []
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
        with torch.inference_mode():
            out = model(h[use], aux[use], pt[use], tf[use]).double().cpu().numpy()
        out_sc = np.full((h.shape[0], 2 * len(LEADS)), np.nan)
        out_sc[use] = out
        pred = np.full((h.shape[0], len(LEADS)), np.nan)
        pred[use] = (anchor[use, None] + np.degrees(np.arctan2(out[:, 0::2], out[:, 1::2]))) % 360.0
        res = {"run_id": run["run_id"], "arch": run["arch"], "seed": run["seed"], "n_params": n_params, "params_match": bool(params_ok),
               "sha256_match": bool(sha_ok), "strict_load": True, "n_state_tensors": len(state), "selected_step": run.get("best_step")}
        ok = sha_ok and params_ok
        for L in SELECTED:
            j = LEADS.index(L)
            m = valid[use, j]
            mae = float(circ(pred[use][m, j], truth[use][m, j]).mean())
            ref_mae = float(run["first_issue_mae_deg"][str(L)])
            d = abs(mae - ref_mae)
            ok &= bool(d <= a.tolerance_deg)
            res["mae_%dh_deg" % L] = mae
            res["ref_mae_%dh_deg" % L] = ref_mae
            res["abs_diff_%dh_deg" % L] = d
            res["n_pairs_%dh" % L] = int(m.sum())
        ref_pred = np.asarray(refout[run["run_id"] + "__pred_deg"], np.float64)
        finite = np.isfinite(ref_pred) & np.isfinite(pred)
        res["max_abs_pred_diff_vs_reference_deg"] = float(np.abs(circ(pred[finite], ref_pred[finite])).max()) if finite.any() else None
        ok &= bool(res["max_abs_pred_diff_vs_reference_deg"] is not None and res["max_abs_pred_diff_vs_reference_deg"] <= a.tolerance_deg)
        res["pass"] = bool(ok)
        all_ok &= bool(ok)
        rows.append(res)
        print("%s %-7s s%d | SHA %s | strict load, %d tensors, %d params | MAE 1/3/6 h = %.4f / %.4f / %.4f (ref %.4f / %.4f / %.4f) | max|dpred| = %s | %s" % (
            "PASS" if ok else "FAIL", run["arch"], run["seed"], "ok" if sha_ok else "MISMATCH", len(state), n_params,
            res["mae_1h_deg"], res["mae_3h_deg"], res["mae_6h_deg"], res["ref_mae_1h_deg"], res["ref_mae_3h_deg"], res["ref_mae_6h_deg"],
            ("%.3e" % res["max_abs_pred_diff_vs_reference_deg"]) if res["max_abs_pred_diff_vs_reference_deg"] is not None else "n/a", run["run_id"]))
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": a.device, "torch": torch.__version__, "numpy": np.__version__,
           "python": sys.version.split()[0], "tolerance_deg": a.tolerance_deg, "frozen_inputs_sha256": ref["frozen_inputs_sha256"],
           "mode": "weight replay of state_dict checkpoints (not re-training)", "n_runs": len(rows), "all_pass": bool(all_ok), "rows": rows,
           "seconds": round(time.time() - t0, 1)}
    outp = a.out or os.path.join(a.root, "replay_result.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED", "| %d runs | %.1f s | %s" % (len(rows), out["seconds"], outp))
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
