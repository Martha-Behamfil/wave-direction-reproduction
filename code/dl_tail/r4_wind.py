# -*- coding: utf-8 -*-
'R4 wind.'








import os, sys, io, json, time, argparse, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r4_common as C
C.setup_paths()
WINDTOOL = os.path.join(C.R1, "_7h_wind_20261104", "tools")
sys.path.insert(0, WINDTOOL)
import numpy as np
from e23_replay import load_feature_pipeline
from probe_clean6h_inputs import load_test_records, gather_original_features, aligned_perturbed_features
from run_clean6h_wind_sensitivity import vector_noise
from paired_block_statistics import paired_block_stats, holm

MAT = os.path.join(C.R1, "_7h_wind_20261104", "material24_72.npz")
E23SRC = os.path.join(C.R1, "e23_ours_full.py")
V7 = os.path.join(C.R1, "e1_results", "v7_weights_main.npz")
TABLES = os.path.join(C.R1, "e1_results")            
RAW = 'local_inputs/P009/data'
OUT = os.path.join(C.OUT, "T_wind"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()
def err(p, y): return np.abs((np.asarray(p, float) - y + 180) % 360 - 180)
def predict(F, g, W):
    q = np.einsum('nf,nfq->nq', F, W[g], optimize=True).astype(np.float32)
    return (np.rad2deg(np.arctan2(q[:, 0], q[:, 1])) % 360).astype(np.float32)
def wjson(p, v):
    q = p + ".part"; io.open(q, "w", encoding="utf-8").write(json.dumps(v, ensure_ascii=False, indent=2)); os.replace(q, p)

def overlay_rows(F, t, coef):
    out = np.array(F, dtype=np.float32, copy=True); out[:, 279:303] = coef[t]; return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe-only", action="store_true")
    a = ap.parse_args()
    z = np.load(MAT, allow_pickle=False)
    select = np.linspace(0, len(z["issue_idx"]) - 1, 20, dtype=int) if a.probe_only else np.arange(len(z["issue_idx"]))
    t, g, h10mat = z["issue_idx"][select], z["grid_id"][select], z["h10"][select]
    latn, lonn = z["latitude_normalized"], z["longitude_normalized"]
    heads = {L: np.load(os.path.join(C.R3, "runs", "heads", f"R3_W_L{L}_h10m0full.npz"), allow_pickle=False) for L in (24, 72)}
    W = {L: heads[L]["W"] for L in heads}
    assert all(W[L].shape == (563, 347, 2) for L in W)
    truth = {L: z[f"L{L}_truth_deg"][select] for L in heads}
    valid = {L: z[f"L{L}_valid"][select] for L in heads}
    log(f" status: {len(t)} key (probe={a.probe_only})")
    cache, _ = C.get_cache()
    coef = np.load(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"), mmap_mode="r")
    F_cache = cache.gather(t, g)
    cache_vs_mat = float(np.abs(F_cache - h10mat).max())
    F_new = overlay_rows(F_cache, t, coef)
    base = {L: predict(F_new, g, W[L]) for L in W}
    baseerr = {L: err(base[L], truth[L]) for L in W}
    p = load_feature_pipeline(E23SRC, V7, TABLES, RAW)
    rec, offset, _ = load_test_records(p, RAW)
    log(f"raw record offset={offset} rows={len(rec['doy'])}")
    zero = gather_original_features(p, rec, offset, t, g)
    zero_new = overlay_rows(zero, t, coef)
    gate = {"status": "", "n": int(len(t)), "probe_only": a.probe_only,
            "cache_vs_material_h10_max_delta": cache_vs_mat,
            "raw_feature_max_delta": float(np.abs(zero - F_cache).max()),
            "raw_feature_max_delta_excl_overlay_cols": float(np.abs(np.delete(zero - F_cache, np.arange(279, 303), axis=1)).max()),
            "per_lead": {str(L): {
                "anchored_zero_max_delta": float(err(predict(aligned_perturbed_features(F_new, zero_new, zero_new), g, W[L]), base[L]).max()),
                "raw_zero_prediction_max_delta": float(err(predict(zero_new, g, W[L]), base[L]).max()),
                "raw_zero_prediction_mean_delta": float(err(predict(zero_new, g, W[L]), base[L]).mean()),
                "base_mae": float(baseerr[L][valid[L]].mean()), "n_valid": int(valid[L].sum())} for L in W},
            "note": 'raw_zero_prediction_* = Trainingfeatures ( file ) vs resumeaxis ( cache)difference ; anchoredafterdifference=0'}
    gate["status"] = "passed" if (cache_vs_mat < 1e-4 and all(x["anchored_zero_max_delta"] < 1e-4 and x["raw_zero_prediction_max_delta"] < 1.0 for x in gate["per_lead"].values())) else "review"
    wjson(os.path.join(OUT, "probe20_zero_gate.json" if a.probe_only else "zero_gate.json"), gate)
    log("ZERO GATE " + json.dumps(gate["status"]) + " cache_vs_mat=%.3e raw_feat=%.3e" % (cache_vs_mat, gate["raw_feature_max_delta"]))
    for L in W:
        log(f"  L{L}: base_mae={gate['per_lead'][str(L)]['base_mae']:.4f} raw_zero_pred_max={gate['per_lead'][str(L)]['raw_zero_prediction_max_delta']:.3e} n={gate['per_lead'][str(L)]['n_valid']}")
    if a.probe_only:
        return
    assert gate["status"] == "passed", 'The unperturbed check failed. Skipping perturbation scenarios.'
    config = {"version": "linear24_72_history_wind_newM0_v1", "leads": [24, 72],
              "model_weight_sha256": {str(L): sha(os.path.join(C.R3, "runs", "heads", f"R3_W_L{L}_h10m0full.npz")) for L in W},
              "material_sha256": sha(MAT), "source_sha256": p.SOURCE_SHA256,
              "overlay_sha256": sha(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy")),
              "m0_table_sha256": sha(os.path.join(C.NEW, "m0_table.npz")),
              "vector_rmse": [1, 2, 3], "seeds": [101, 202, 303], "gamma": 1.0, "model_refitted": False,
              "noise": "Four spatial modes plus causal AR1 rho=exp(-1/6); realized vector RMSE calibrated.",
              "scope": "Historical-input forecasting; every wind-dependent column reconstructed. No actual target-time wind input.",
              "rounding_origin": "frozen_new(cache+overlay279-302)+(raw_noisy_new-raw_zero_new), only after raw-feature equivalence below 1e-4",
              "frozen_feature": "h10 cache gather + R3 new-M0 overlay cols 279-302 (identical to round-3 inference path)",
              "family": 6, "primary_block_hours": 168, "sensitivity_block_hours": 336, "B": 5000,
              "source_code_sha256": sha(os.path.abspath(__file__)), "protocol_reference": "_7h_wind_20261104 tools/run_linear24_72_wind.py"}
    cp = os.path.join(OUT, "config.json")
    if os.path.exists(cp):
        assert json.load(io.open(cp, encoding="utf-8")) == config, 'Use a new work directory when changing the protocol.'
    else:
        wjson(cp, config)
    digest = sha(cp)
    stats = []; blocks_csv = [["lead", "sigma", "block_lo", "block_hi", "n_valid", "sum_diff_deg", "mean_diff_deg"]]
    for sigma in (1, 2, 3):
        differences = {L: [] for L in W}
        for seed in (101, 202, 303):
            paths = {L: os.path.join(OUT, f"L{L}_sigma{sigma}_seed{seed}.npz") for L in W}
            if all(os.path.exists(q) for q in paths.values()):
                for L, q in paths.items():
                    c = np.load(q, allow_pickle=False); assert str(c["config_sha256"]) == digest
                    differences[L].append(c["difference_deg"])
                log(f"already exists, sigma={sigma} seed={seed}"); continue
            du, dv = vector_noise(rec["u"].shape, latn, lonn, seed, sigma)
            measured = float(np.sqrt(np.mean(du.astype(float) ** 2 + dv.astype(float) ** 2))); assert abs(measured - sigma) < 1e-5
            noisy = dict(rec); noisy["u"] = rec["u"] + du; noisy["v"] = rec["v"] + dv
            fn = gather_original_features(p, noisy, offset, t, g)
            fn_new = overlay_rows(fn, t, coef)
            fa = aligned_perturbed_features(F_new, zero_new, fn_new)
            for L in W:
                pred = predict(fa, g, W[L]); ne = err(pred, truth[L]); d = ne - baseerr[L]
                q = paths[L] + ".part"
                with open(q, "wb") as f:
                    np.savez_compressed(f, issue_idx=t, grid_id=g, target_idx=t + L, valid=valid[L], truth_deg=truth[L],
                                        base_prediction_deg=base[L], prediction_deg=pred, base_error_deg=baseerr[L],
                                        error_deg=ne, difference_deg=d, measured_vector_rmse=np.array(measured),
                                        seed=np.array(seed), config_sha256=np.array(digest))
                os.replace(q, paths[L])
                differences[L].append(d)
            log(f"SCENARIO COMPLETE sigma={sigma} seed={seed} elapsed={time.time()-T0:.0f}s")
            del du, dv, noisy, fn, fn_new, fa
        for L in W:
            d = np.mean(np.stack(differences[L]), axis=0)
            st = paired_block_stats(d, t, 168, valid=valid[L]); sens = paired_block_stats(d, t, 336, valid=valid[L])
            bid = (t - t.min()) // 168
            for b in np.unique(bid):
                m_ = bid == b
                blocks_csv.append([L, sigma, int(t[m_].min()), int(t[m_].max()), int(valid[L][m_].sum()),
                                   float(d[m_][valid[L][m_]].sum()), float(d[m_][valid[L][m_]].mean())])
            stats.append({"lead": L, "sigma": sigma, "base_mae": float(baseerr[L][valid[L]].mean()),
                          "mean_delta": float(d[valid[L]].mean()),
                          "per_seed_delta": [float(v[valid[L]].mean()) for v in differences[L]],
                          "blocks7": st, "blocks14": sens, "n_valid": int(valid[L].sum())})
            wjson(os.path.join(OUT, "progress.json"), {"completed_stats": stats, "model_refitted": False})
    adjusted = holm([x["blocks7"]["p_raw_add_one"] for x in stats])
    for x, q in zip(stats, adjusted):
        x["p_Holm_6"] = float(q)
    wjson(os.path.join(OUT, "final_results.json"), {"status": "linear24_72_newM0_wind_sensitivity_complete",
                                                    "results": stats, "config_sha256": digest, "zero_gate": gate})
    import csv
    with open(os.path.join(OUT, "block_sums.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(blocks_csv)
    md = [f"# T_wind · 24/72 h historicalwind sensitivity(new M0 ,generate {C.now()})", "",
          f"- protocol = `_7h_wind_20261104`( 11,388 key/ /σ=1/2/3 m/s/seed 101/202/303/168 h block + Holm(6)), new , features=cache+new ( path ). :cache vs material {cache_vs_mat:.1e};raw features {gate['raw_feature_max_delta']:.1e};anchoredzero perturbation=0.",
          f"- raw zero perturbationprediction (Trainingfeatures vs resumeaxis ):L24 max {gate['per_lead']['24']['raw_zero_prediction_max_delta']:.2e}°/mean {gate['per_lead']['24']['raw_zero_prediction_mean_delta']:.2e}°;L72 max {gate['per_lead']['72']['raw_zero_prediction_max_delta']:.2e}°.",
          '- :already target ERA5 experimentonly ; leadscurrentonly (None );6 h GBM wind sensitivity .', "",
          '| leads | σ (m/s) | base MAE | Δ mean | perseed Δ | 7d block p( ) | Holm(6) |', "|---|---|---|---|---|---|---|"]
    for x in stats:
        md.append(f"| {x['lead']} | {x['sigma']} | {x['base_mae']:.3f} | {x['mean_delta']:+.4f} | "
                  + "/".join(f"{v:+.4f}" for v in x["per_seed_delta"]) + f" | {x['blocks7']['p_raw_add_one']:.3f} | {x['p_Holm_6']:.3f} |")
    io.open(os.path.join(OUT, "T_wind_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    log("ALL 24/72 NEW-M0 WIND SCENARIOS COMPLETE")

if __name__ == "__main__":
    main()
