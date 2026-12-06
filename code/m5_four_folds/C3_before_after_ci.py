# -*- coding: utf-8 -*-
r"""
C3_before_after_ci.py — for every fold in which the corrected (M0-base) validation reselects λ for at least one
model/variable, evaluate the TEST metrics of the archived-λ weights versus the corrected-λ weights from the saved
per-sample predictions (C3_replay_preds_{fold}_m0fix.npz): overall / monthly / seasonal MAE and paired CIs versus the
M0 climatology under both protocols. Folds with no change are reported as identical (the archived-λ predictions are
not saved separately because they are bit-identical to the corrected ones).
Outputs: OUTD/C3_before_after_ci.json, OUTD/C3_before_after_mdts.csv (changed models only), OUTD/C3_before_after_summary.md
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, csv, time
import numpy as np
import pandas as pd
ROOT = 'local_inputs/P039/lunwen_xiugai'
E1 = os.path.join(ROOT, "e1_results")
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'round_2_20261202', "out", "C3_m5")
DIRS = ["mwd", "mdww", "mdts"]
MODELS = ["M4_v7C", "M5_v7D", "M6_raw"]
T0 = time.time()

def circ_err(p, a):
    d = np.abs(p - a) % 360
    return np.where(d <= 180, d, 360 - d)
def paired_block_stats(diff, issue_idx, block_hours=168, anchor_idx=210384, nboot=5000, seed=20261104):
    diff = np.asarray(diff, dtype=np.float64); issue = np.asarray(issue_idx, dtype=np.int64)
    blocks = (issue - anchor_idx) // block_hours
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums, counts = np.bincount(inverse, weights=diff), np.bincount(inverse)
    rng = np.random.default_rng(seed); boot = np.empty(nboot)
    for lo in range(0, nboot, 1000):
        hi = min(nboot, lo + 1000); ix = rng.integers(0, len(ids), size=(hi - lo, len(ids)))
        boot[lo:hi] = sums[ix].sum(1) / counts[ix].sum(1)
    p = min(1.0, 2 * (min(np.count_nonzero(boot <= 0), np.count_nonzero(boot >= 0)) + 1) / (nboot + 1))
    return dict(mean_difference=float(sums.sum() / counts.sum()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(), p_raw_add_one=p, n_blocks=len(ids), nboot=nboot)
def daily_bootstrap(e6, e7, ok_all, day_key, uniq, nboot=1000, seed=7):
    rng = np.random.default_rng(seed)
    blk = {d: np.where(day_key == d)[0] for d in uniq}
    diffs = []
    for _ in range(nboot):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([blk[d] for d in sel]); ok = ok_all[idx]
        diffs.append(e6[idx][ok].mean() - e7[idx][ok].mean())
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

out = {"per_fold": {}}
rows = []
for fold in ["f1", "f2", "f3", "main"]:
    rj = os.path.join(OUTD, f"C3_replay_{fold}_m0fix.json")
    if not os.path.exists(rj):
        out["per_fold"][fold] = {"status": "replay missing"}; continue
    R = json.load(open(rj, encoding="utf-8")); J = json.load(open(os.path.join(E1, f"e1_full_{fold}_m0.json"), encoding="utf-8"))
    changed = [k for k, v in R["lambda_changed"].items() if v]
    rec = {"lambda_changed": changed, "lambda_archived": R["best_lam_archived_M3base"], "lambda_corrected": R["best_lam"], "models": {}}
    if not changed:
        rec["status"] = "λ identical under both validation bases for all 9 (variant, variable) pairs → test predictions, Table 10 cells, CIs, monthly and seasonal values are identical to the original run (see C3_reconciliation_summary.json)"
        rec["table10_mwd"] = {"M0": R["overall"]["mwd/M0_clim"]["mae"], "M5": R["overall"]["mwd/M5_v7D"]["mae"], "original_M5": J["overall"]["mwd/M5_v7D"]["mae"]}
        out["per_fold"][fold] = rec; continue
    z = np.load(os.path.join(OUTD, f"C3_replay_preds_{fold}_m0fix.npz"))
    times = pd.DatetimeIndex(z["times"]); month = np.asarray(z["month"]); year = np.asarray(z["year"])
    day_key = year.astype(np.int64) * 1000 + np.round(np.asarray(z["doy"])).astype(int); uniq = np.unique(day_key)
    t_abs = ((times - pd.Timestamp("2001-01-01 00:00")) / pd.Timedelta(hours=1)).values.astype(np.int64)
    anchor = int(t_abs[0])
    for key in changed:
        va, v = key.split("/"); mdl = {"C": "M4_v7C", "D": "M5_v7D", "raw": "M6_raw"}[va]
        a = np.asarray(z[f"true__{v}"]); ok = np.isfinite(a)
        p_new = np.asarray(z[f"{v}__{mdl}"]); p_old = np.asarray(z[f"{v}__{mdl}__archivedlambda"])
        e0 = circ_err(np.asarray(z[f"{v}__M0_clim"]), a); e_new = circ_err(p_new, a); e_old = circ_err(p_old, a)
        d = np.minimum(np.abs(p_new - p_old), 360 - np.abs(p_new - p_old))
        m = {"lambda_archived": R["best_lam_archived_M3base"][key], "lambda_corrected": R["best_lam"][key],
             "val_mae_archived_base_M3": R["val_selection"][f"M3/{key}"]["mae_mean_of_files"], "val_mae_corrected_base_M0": R["val_selection"][f"M0/{key}"]["mae_mean_of_files"],
             "test_MAE_archived_lambda": float(e_old[ok].mean()), "test_MAE_corrected_lambda": float(e_new[ok].mean()),
             "test_MAE_original_json": J["overall"][f"{v}/{mdl}"]["mae"], "n_valid": int(ok.sum()),
             "pred_diff_new_vs_old_deg": {"mean": float(d.mean()), "max": float(d.max()), "frac_exact_equal": float((d == 0).mean())}}
        for mo in sorted(set(month.tolist())):
            mm = month == mo
            m.setdefault("monthly_archived_lambda", {})[f"{mo:02d}"] = float(e_old[mm][ok[mm]].mean())
            m.setdefault("monthly_corrected_lambda", {})[f"{mo:02d}"] = float(e_new[mm][ok[mm]].mean())
            m.setdefault("monthly_original_json", {})[f"{mo:02d}"] = J["monthly"][f"{mo:02d}"][f"{v}/{mdl}"]
        for nm, ml in [("winter_123", [1, 2, 3]), ("transition_45", [4, 5]), ("summer_6", [6])]:
            mm = np.isin(month, ml)
            if mm.sum() == 0:
                continue
            m.setdefault("season_archived_lambda", {})[nm] = float(e_old[mm][ok[mm]].mean())
            m.setdefault("season_corrected_lambda", {})[nm] = float(e_new[mm][ok[mm]].mean())
            m.setdefault("season_original_json", {})[nm] = J["season"][nm][f"{v}/{mdl}"]
        if mdl == "M5_v7D":
            ci_old = {"daily1000_seed7": daily_bootstrap(e0, e_old, ok, day_key, uniq)}
            ci_new = {"daily1000_seed7": daily_bootstrap(e0, e_new, ok, day_key, uniq)}
            idx = np.broadcast_to(t_abs[:, None], ok.shape)[ok]
            for nm, e7 in [("old", e_old), ("new", e_new)]:
                df = (e0 - e7)[ok].astype(np.float64)
                (ci_old if nm == "old" else ci_new)["7day5000_anchor_teststart"] = paired_block_stats(df, idx, 168, anchor, 5000)
                (ci_old if nm == "old" else ci_new)["7day20000_anchor_teststart"] = paired_block_stats(df, idx, 168, anchor, 20000)
                (ci_old if nm == "old" else ci_new)["7day5000_anchor0"] = paired_block_stats(df, idx, 168, 0, 5000)
            m["ci_reduction_M0_minus_M5_archived_lambda"] = ci_old; m["ci_reduction_M0_minus_M5_corrected_lambda"] = ci_new
            if fold == "main":
                df = (e0 - e_old)[ok].astype(np.float64); ci_old["7day5000_anchor210384"] = paired_block_stats(df, idx, 168, 210384, 5000)
                df = (e0 - e_new)[ok].astype(np.float64); ci_new["7day5000_anchor210384"] = paired_block_stats(df, idx, 168, 210384, 5000)
                m["ci_reduction_M0_minus_M5_archived_lambda"] = ci_old; m["ci_reduction_M0_minus_M5_corrected_lambda"] = ci_new
            if "bootstrap_ci" in J:
                m["ci_daily_original_json"] = J["bootstrap_ci"][v]["gain"]
        rec["models"][key] = m
        rows.append(dict(fold=fold, model=mdl, var=v, lambda_archived=m["lambda_archived"], lambda_corrected=m["lambda_corrected"],
                         val_MAE_M3base_by_lambda=json.dumps(R["val_selection"][f"M3/{key}"]["mae_mean_of_files"]), val_MAE_M0base_by_lambda=json.dumps(R["val_selection"][f"M0/{key}"]["mae_mean_of_files"]),
                         test_MAE_original_json=m["test_MAE_original_json"], test_MAE_archived_lambda_replay=m["test_MAE_archived_lambda"], test_MAE_corrected_lambda=m["test_MAE_corrected_lambda"],
                         delta_corrected_minus_archived=m["test_MAE_corrected_lambda"] - m["test_MAE_archived_lambda"],
                         in_Table_10=int(v == "mwd" and mdl == "M5_v7D"),
                         ci_daily1000_archived=json.dumps(m.get("ci_reduction_M0_minus_M5_archived_lambda", {}).get("daily1000_seed7")),
                         ci_daily1000_corrected=json.dumps(m.get("ci_reduction_M0_minus_M5_corrected_lambda", {}).get("daily1000_seed7")),
                         ci7d5000_archived=json.dumps(m.get("ci_reduction_M0_minus_M5_archived_lambda", {}).get("7day5000_anchor_teststart", {}).get("ci95")),
                         ci7d5000_corrected=json.dumps(m.get("ci_reduction_M0_minus_M5_corrected_lambda", {}).get("7day5000_anchor_teststart", {}).get("ci95")),
                         ci7d20000_archived=json.dumps(m.get("ci_reduction_M0_minus_M5_archived_lambda", {}).get("7day20000_anchor_teststart", {}).get("ci95")),
                         ci7d20000_corrected=json.dumps(m.get("ci_reduction_M0_minus_M5_corrected_lambda", {}).get("7day20000_anchor_teststart", {}).get("ci95")),
                         pred_mean_abs_change_deg=m["pred_diff_new_vs_old_deg"]["mean"], pred_max_change_deg=m["pred_diff_new_vs_old_deg"]["max"], pred_frac_unchanged=m["pred_diff_new_vs_old_deg"]["frac_exact_equal"]))
        print(f"[{time.time()-T0:5.0f}s] {fold} {key}: λ {m['lambda_archived']}→{m['lambda_corrected']}  test MAE {m['test_MAE_archived_lambda']:.4f}→{m['test_MAE_corrected_lambda']:.4f} (orig JSON {m['test_MAE_original_json']:.4f})", flush=True)
    rec["status"] = f"λ changed for {changed}; corrected evaluation is the frozen result; archived-λ evaluation given for before/after"
    out["per_fold"][fold] = rec
    del z
json.dump(out, open(os.path.join(OUTD, "C3_before_after_ci.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if rows:
    with open(os.path.join(OUTD, "C3_lambda_changed_before_after.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
    L = ['# λ items beforeafterverification(C3_before_after_ci.py)', "", '| fold | model | variable | λ previous(M3 Validation) | λ new(M0 Validation) | Validation MAE λ previous/new | Test MAE JSON | Test MAE previous λ( ) | Test MAE new λ | Δ(new−previous) | daily blocks 1000 CI previous | daily blocks 1000 CI new | 7-day blocks 5000 CI previous | 7-day blocks 5000 CI new | prediction /maximum (°) |', "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['fold']} | {r['model']} | {r['var']} | {r['lambda_archived']} | {r['lambda_corrected']} | {r['val_MAE_M3base_by_lambda']} / {r['val_MAE_M0base_by_lambda']} | {r['test_MAE_original_json']:.4f} | {r['test_MAE_archived_lambda_replay']:.4f} | {r['test_MAE_corrected_lambda']:.4f} | {r['delta_corrected_minus_archived']:+.4f} | {r['ci_daily1000_archived']} | {r['ci_daily1000_corrected']} | {r['ci7d5000_archived']} | {r['ci7d5000_corrected']} | {r['pred_mean_abs_change_deg']:.4f} / {r['pred_max_change_deg']:.2f} |")
    open(os.path.join(OUTD, "C3_lambda_changed_before_after.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("done", time.time() - T0)
