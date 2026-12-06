# -*- coding: utf-8 -*-
'M5 ws main.'










import os, sys, json, time, hashlib
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
WD = 'local_inputs/P033/lunwen_xiugai'
sys.path.insert(0, WD)
OUT = os.path.join(WD, "e1_results", "m5_wind_sens")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)


def weighted_block_totals(diff, blocks):
    diff = np.asarray(diff, dtype=np.float64)
    blocks = np.asarray(blocks)
    assert diff.ndim == 1 and blocks.shape == diff.shape and np.isfinite(diff).all()
    unique, inverse = np.unique(blocks, return_inverse=True)
    return unique, np.bincount(inverse, weights=diff), np.bincount(inverse)

def paired_block_stats(diff, issue_idx, block_hours=168, anchor_idx=210384,
                       nboot=5000, seed=20261104, valid=None):
    diff = np.asarray(diff, dtype=np.float64)
    issue = np.asarray(issue_idx, dtype=np.int64)
    assert issue.shape == diff.shape
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        assert mask.shape == issue.shape
        diff, issue = diff[mask], issue[mask]
    assert len(diff) > 0 and np.isfinite(diff).all()
    blocks = (issue - anchor_idx) // block_hours
    ids, sums, counts = weighted_block_totals(diff, blocks)
    assert len(ids) >= 2
    point = float(sums.sum() / counts.sum())
    assert abs(point - float(diff.mean())) < 1e-10
    rng = np.random.default_rng(seed)
    boot = np.empty(nboot, dtype=np.float64)
    for lo in range(0, nboot, 1000):
        hi = min(nboot, lo + 1000)
        ix = rng.integers(0, len(ids), size=(hi - lo, len(ids)))
        boot[lo:hi] = sums[ix].sum(1) / counts[ix].sum(1)
    p = min(1.0, 2 * (min(np.count_nonzero(boot <= 0), np.count_nonzero(boot >= 0)) + 1) / (nboot + 1))
    return dict(mean_difference=point, ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                p_raw_add_one=p, n=int(counts.sum()), n_blocks=len(ids), nboot=nboot,
                block_hours=block_hours, anchor_issue_idx=anchor_idx, seed=seed,
                min_resolvable_p=2 / (nboot + 1),
                p_formula="min(1,2*(min(count(bootstrap_mean<=0),count(bootstrap_mean>=0))+1)/(B+1))",
                weighting="resampled block error totals divided by resampled valid sample totals")


def vector_noise(shape, latitude, longitude, seed, rmse):
    """Four spatial modes with stationary AR(1) coefficients, six-hour scale."""
    T, G = shape
    lat, lon = np.asarray(latitude, float), np.asarray(longitude, float)
    assert lat.shape == lon.shape == (G,)
    x = (lon - lon.mean()) / max(lon.std(), 1e-12)
    y = (lat - lat.mean()) / max(lat.std(), 1e-12)
    basis = np.stack((np.ones(G), x, y, x * y))
    basis /= np.sqrt(np.mean(basis * basis, axis=1, keepdims=True))
    rng = np.random.default_rng(seed)
    rho = np.exp(-1 / 6)
    c = np.empty((T, 2, 4), dtype=np.float64)
    c[0] = rng.normal(size=(2, 4))
    innovation = rng.normal(size=(T - 1, 2, 4))
    for i in range(1, T):
        c[i] = rho * c[i - 1] + np.sqrt(1 - rho * rho) * innovation[i - 1]
    a = np.einsum('tcm,mg->tcg', c, basis, optimize=True)
    norm = np.sqrt(np.mean(np.square(a).sum(axis=1)))
    assert norm > 0
    a *= float(rmse) / norm
    return a[:, 0].astype(np.float32), a[:, 1].astype(np.float32)


from _m5_infer import (W, DIRS, load_multi, m5_predict, circ_err)

SIGMAS = [1.0, 2.0, 3.0]
SEEDS = [101, 202, 303]
ANCHOR = 210384  

log('Loading the full test window')
rec = load_multi([(2025, "1-6"), (2025, "7-12"), (2026, "1-6")])
Tt, G = rec["u"].shape
log(f"full window {Tt}×{G}")


lat2d, lon2d = W["lat"], W["lon"]
jj, ii = np.where(W["ocean"])
g_lat, g_lon = lat2d[jj], lon2d[ii]
assert g_lat.shape == (G,)


issue_idx = ANCHOR + np.arange(Tt, dtype=np.int64)
yy, mo, dd = rec["year"], rec["month"], np.round(rec["doy"]).astype(int)

day_cum = np.zeros(Tt, dtype=np.int64)
_dkey = yy.astype(np.int64) * 1000 + dd
_u, _inv = np.unique(_dkey, return_inverse=True)
day_cum = _inv.astype(np.int64)
n_days = len(_u)
log(f"window coverage {n_days} days")


P = np.load(os.path.join(WD, "e1_results", "e1_preds_main.npz"), mmap_mode="r")
base_err, valid_all = {}, {}
for v in DIRS:
    pred = m5_predict(rec["doy"], rec["hour"], rec["u"], rec["v"], v)
    saved = np.asarray(P[f"{v}__M5_v7D"]).astype(np.float32)
    gd = circ_err(pred, saved).max()
    assert gd == 0.0, f"{v} unperturbed inference check failed {gd}"
    valid_all[v] = np.isfinite(rec["true"][v])
    base_err[v] = circ_err(pred, rec["true"][v]).astype(np.float32)
    log(f"baseline {v}: MAE={base_err[v][valid_all[v]].mean():.4f}° (tolerance=0.000000°)")


rng_sub = np.random.default_rng(42)
flat_n = Tt * G
sub_flat = np.sort(rng_sub.choice(flat_n, size=100000, replace=False))
sub_t, sub_g = sub_flat // G, sub_flat % G

cfg = dict(
    version="m5_v7D_conditional_wind_v1",
    weights='e1_results/v7_weights_main.npz (main fold: train 2001–2023, validate in 2024, test in 2025 and the first half of 2026, with the analytical M3 baseline)',
    zero_gate='Rebuilt forecasts versus e1_preds_main.npz across 12,992 times and 563 points. Maximum angular difference across three variables is 0.000000° (m5_wind_sens/zero_gate.json).',
    seeds=SEEDS, vector_rmse_m_s=SIGMAS,
    wind_times="Same-time conditional estimation: inputs are wind at t, t-24h, t-72h (all inside the evaluation window); no future wind by construction",
    noise="Four spatial modes [1,x,y,x*y], independent u/v AR(1) coefficients rho=exp(-1/6); realized vector RMSE calibrated over source axis (identical generator to wind_sens_full)",
    protocol="Frozen W_v7D/W_v6/W_h/BC/wind_clim; only build_feats recomputed from perturbed wind; no re-fitting; base (pred_M3) is wind-climatology-only and unchanged",
    evaluation="All 12992 hours x 563 ocean points of the legal test window (conditional estimation has no issue-time subsampling)",
    statistics="paired_block_stats identical to wind_sens_full: 7-day and 14-day blocks, 5000 bootstrap, anchor_issue_idx=210384",
    seed_interpretation="Fixed three perturbation realizations; average errors, not averaged predictions; no independent replication claim",
)
with open(os.path.join(OUT, "config.json"), "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
config_sha = hashlib.sha256(open(os.path.join(OUT, "config.json"), "rb").read()).hexdigest()

results = {}
for sigma in SIGMAS:
    key = f"{sigma:g}"
    results[key] = {"cases": [], "vars": {}}
    
    mean_diff = {v: np.zeros((Tt, G), dtype=np.float64) for v in DIRS}
    for seed in SEEDS:
        du, dv = vector_noise((Tt, G), g_lat, g_lon, seed, sigma)
        measured = float(np.sqrt(np.mean(np.square(du.astype(float)) + np.square(dv.astype(float)))))
        assert abs(measured - sigma) < 1e-5, f"RMSE calibration failed {measured}"
        u_noisy = rec["u"] + du
        v_noisy = rec["v"] + dv
        scen = {"seed": seed, "sigma": sigma, "measured_rmse": measured, "vars": {}}
        diffs = {}
        for v in DIRS:
            pred = m5_predict(rec["doy"], rec["hour"], u_noisy, v_noisy, v)
            err = circ_err(pred, rec["true"][v]).astype(np.float32)
            diff = (err - base_err[v]).astype(np.float32)
            diffs[v] = diff
            ok = valid_all[v]
            mean_diff[v] += diff / len(SEEDS)
            scen["vars"][v] = {"mae": float(err[ok].mean()),
                               "delta": float(diff[ok].mean())}
        results[key]["cases"].append(scen)
        
        if True:
            d_mwd = diffs["mwd"]
            okf = valid_all["mwd"].astype(np.float64)
            dfull = d_mwd.astype(np.float64) * okf
            day_sums = np.zeros((n_days, G)); day_cnt = np.zeros((n_days, G))
            np.add.at(day_sums, day_cum, dfull)
            np.add.at(day_cnt, day_cum, okf)
            fn = os.path.join(OUT, f"sigma{key}_seed{seed}.npz")
            np.savez_compressed(
                fn, day_idx=day_cum, day_sums=day_sums.astype(np.float64), day_cnt=day_cnt.astype(np.int32),
                mwd_sub_t=sub_t.astype(np.int32), mwd_sub_g=sub_g.astype(np.int32),
                mwd_sub_diff=d_mwd[sub_t, sub_g].astype(np.float32),
                mwd_sub_baseerr=base_err["mwd"][sub_t, sub_g],
                mwd_sub_truth=rec["true"]["mwd"][sub_t, sub_g],
                sigma_vector_rmse_m_s=np.array(measured), seed=np.array(seed),
                config_sha256=np.array(config_sha))
        log(f"σ={sigma} seed={seed}: mwd MAE {scen['vars']['mwd']['mae']:.4f} (Δ={scen['vars']['mwd']['delta']:+.4f}°) saved")
    
    for v in DIRS:
        ok = valid_all[v]
        md = mean_diff[v][ok]
        idx = np.broadcast_to(issue_idx[:, None], (Tt, G))[ok]
        results[key]["vars"][v] = {
            "fixed_seed_mean_error_difference": float(md.mean()),
            "mae_cases": [c["vars"][v]["mae"] for c in results[key]["cases"]],
            "delta_cases": [c["vars"][v]["delta"] for c in results[key]["cases"]],
            "paired_7day": paired_block_stats(md, idx, valid=None, seed=2026110406),
            "paired_14day": paired_block_stats(md, idx, valid=None, block_hours=336, seed=2026111406),
        }
    r7 = results[key]["vars"]["mwd"]["paired_7day"]
    log(f"σ={sigma} mwd: Δ={r7['mean_difference']:+.4f}° CI[{r7['ci95'][0]:+.4f},{r7['ci95'][1]:+.4f}] p={r7['p_raw_add_one']:.6f}")

final = dict(config=cfg, zero_gate={"status": "passed", "detail": "see m5_wind_sens/zero_gate.json"},
             interpretation="Sensitivity under this specified error structure only; sigma values are simulation settings, not measured operational error; conditional-estimation mode (inputs same-time wind, unlike advance-forecast history-wind perturbation)",
             per_sigma=results)
with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(final, f, indent=1, ensure_ascii=False)
log('Complete')
