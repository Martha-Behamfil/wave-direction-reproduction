# -*- coding: utf-8 -*-
'M5 infer.'





import os, json, time
import numpy as np
import xarray as xr
import pandas as pd

WD = 'local_inputs/P031/lunwen_xiugai'
DATA = 'local_inputs/P032/data'
WAVES, WIND = os.path.join(DATA, "WAVES"), os.path.join(DATA, "WIND")
OUT = os.path.join(WD, "e1_results", "m5_wind_sens")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

W = np.load(os.path.join(WD, "e1_results", "v7_weights_main.npz"))
DIRS = ["mwd", "mdww", "mdts"]
K_DPY, K_DPH = int(W["k_dpy"]), int(W["k_dph"])
NFEAT = int(W["n_feat"])
N_DOY, N_HOUR = 73, 12
SC_RAW, SC_ANO = float(W["sc_raw"]), float(W["sc_ano"])
LAGS = [int(x) for x in W["lags"]]
DOY_BINS = np.linspace(365.25 / (2 * N_DOY), 365.25 - 365.25 / (2 * N_DOY), N_DOY)
HOUR_BINS = np.linspace(24 / (2 * N_HOUR), 24 - 24 / (2 * N_HOUR), N_HOUR)
ocean = W["ocean"]

prb = xr.open_dataset(os.path.join(WAVES, "2001_1-6_waves.nc"))
lat_w = prb["latitude"].values.copy(); lon_w = prb["longitude"].values.copy()
prb.close()
prb_u = xr.open_dataset(os.path.join(WIND, "2001_1-6_wind.nc"))
lat_u = prb_u["latitude"].values.copy(); lon_u = prb_u["longitude"].values.copy()
prb_u.close()
lat_idx = np.array([np.argmin(np.abs(lat_u - t)) for t in lat_w])
lon_idx = np.array([np.argmin(np.abs(lon_u - t)) for t in lon_w])
log('Grid alignment complete')

def build_X(doy, hour):
    N = len(doy); X = np.zeros((N, NFEAT)); c = 0
    for k in range(1, K_DPY + 1):
        X[:, c] = np.sin(2 * np.pi * k * doy / 365.25); c += 1
        X[:, c] = np.cos(2 * np.pi * k * doy / 365.25); c += 1
    for k in range(1, K_DPH + 1):
        X[:, c] = np.sin(2 * np.pi * k * hour / 24.0); c += 1
        X[:, c] = np.cos(2 * np.pi * k * hour / 24.0); c += 1
    X[:, c] = 1.0
    return X

def bilin(doy, hour, arr):
    di = np.clip(np.searchsorted(DOY_BINS, doy), 1, N_DOY - 1)
    hi = np.clip(np.searchsorted(HOUR_BINS, hour), 1, N_HOUR - 1)
    fd = np.clip((doy - DOY_BINS[di - 1]) / np.maximum(DOY_BINS[di] - DOY_BINS[di - 1], 1e-6), 0, 1)
    fh = np.clip((hour - HOUR_BINS[hi - 1]) / np.maximum(HOUR_BINS[hi] - HOUR_BINS[hi - 1], 1e-6), 0, 1)
    w00 = ((1 - fd) * (1 - fh))[:, None]; w01 = ((1 - fd) * fh)[:, None]
    w10 = (fd * (1 - fh))[:, None]; w11 = (fd * fh)[:, None]
    return w00 * arr[di - 1, hi - 1] + w01 * arr[di - 1, hi] + w10 * arr[di, hi - 1] + w11 * arr[di, hi]

def load_pair(fw, fu):
    ds = xr.open_dataset(fw)
    t = pd.DatetimeIndex(ds["time"].values)
    rec = {"doy": t.dayofyear.values.astype(float), "hour": t.hour.values.astype(float),
           "year": t.year.values, "month": t.month.values,
           "true": {v: ds[v].values[:, ocean].astype(np.float32) for v in DIRS}}
    ds.close()
    du = xr.open_dataset(fu)
    tk = "valid_time" if "valid_time" in du.dims else "time"
    tu = pd.DatetimeIndex(du[tk].values)
    _, isel, iu = np.intersect1d(t.values, tu.values, return_indices=True)
    u = du["u10"].values.astype(np.float32)[:, lat_idx][:, :, lon_idx][:, ocean]
    v = du["v10"].values.astype(np.float32)[:, lat_idx][:, :, lon_idx][:, ocean]
    rec["u"], rec["v"] = u[iu], v[iu]
    for k in ["doy", "hour", "year", "month"]:
        rec[k] = rec[k][isel]
    for vv in DIRS:
        rec["true"][vv] = rec["true"][vv][isel]
    du.close()
    return rec

def load_multi(pairs):
    parts = [load_pair(os.path.join(WAVES, f"{yy}_{hh}_waves.nc"),
                       os.path.join(WIND, f"{yy}_{hh}_wind.nc")) for yy, hh in pairs]
    out = {}
    for k in ["doy", "hour", "year", "month"]:
        out[k] = np.concatenate([p[k] for p in parts])
    out["true"] = {v: np.concatenate([p["true"][v] for p in parts]) for v in DIRS}
    out["u"] = np.concatenate([p["u"] for p in parts])
    out["v"] = np.concatenate([p["v"] for p in parts])
    return out

def pred_harm(doy, hour, v):
    X = build_X(doy, hour)
    s = X @ W[f"W_h_{v}"][:, :, 0]; c = X @ W[f"W_h_{v}"][:, :, 1]
    return np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)

def pred_M2(doy, hour, v):
    a0 = pred_harm(doy, hour, v)
    bs, bc = W[f"BC_s_{v}"], W[f"BC_c_{v}"]
    rs = bilin(doy, hour, bs.astype(np.float32)); rc = bilin(doy, hour, bc.astype(np.float32))
    n = np.sqrt(rs ** 2 + rc ** 2 + 1e-12); rs /= n; rc /= n
    r0 = np.deg2rad(a0)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)

def interp_windclim(doy, hour):
    di = np.clip(np.searchsorted(DOY_BINS, doy), 1, N_DOY - 1)
    hi = np.clip(np.searchsorted(HOUR_BINS, hour), 1, N_HOUR - 1)
    fd = np.clip((doy - DOY_BINS[di - 1]) / np.maximum(DOY_BINS[di] - DOY_BINS[di - 1], 1e-6), 0, 1)
    fh = np.clip((hour - HOUR_BINS[hi - 1]) / np.maximum(HOUR_BINS[hi] - HOUR_BINS[hi - 1], 1e-6), 0, 1)
    w00 = ((1 - fd) * (1 - fh))[:, None, None]; w01 = ((1 - fd) * fh)[:, None, None]
    w10 = (fd * (1 - fh))[:, None, None]; w11 = (fd * fh)[:, None, None]
    wc = W["wind_clim"]
    return (w00 * wc[di - 1, hi - 1] + w01 * wc[di - 1, hi]
            + w10 * wc[di, hi - 1] + w11 * wc[di, hi]).astype(np.float32)

def climwind_feats(uv):
    un = uv[:, :, 0] / SC_RAW; vn = uv[:, :, 1] / SC_RAW
    return np.stack([un, vn, un ** 2, vn ** 2, un * vn, np.ones_like(un)], axis=-1).astype(np.float32)

def pred_M3(doy, hour, v):
    a2 = pred_M2(doy, hour, v)
    F = climwind_feats(interp_windclim(doy, hour))
    R = np.einsum('tnf,nfq->tnq', F, W[f"W_v6_{v}"])
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    rs = R[:, :, 0] / nr; rc = R[:, :, 1] / nr
    r0 = np.deg2rad(a2)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)

def wind_anoms(doy, hour, u, v):
    uv = interp_windclim(doy, hour)
    return ((u - uv[:, :, 0]) / SC_ANO).astype(np.float32), ((v - uv[:, :, 1]) / SC_ANO).astype(np.float32)

def build_feats_from_anom(up, vp):
    'Build feats from anom.'
    fC = np.stack([up, vp, up ** 2, vp ** 2, up * vp, np.ones_like(up)], axis=-1).astype(np.float32)
    fDL = [fC]
    for L in LAGS:
        uL = np.roll(up, L, axis=0); vL = np.roll(vp, L, axis=0)
        uL[:L] = up[0]; vL[:L] = vp[0]
        fDL.append(np.stack([uL, vL, uL ** 2, vL ** 2, uL * vL], axis=-1))
    return np.concatenate(fDL, axis=-1).astype(np.float32)

def apply_res(base_deg, F, Wv):
    R = np.einsum('tnf,nfq->tnq', F, Wv)
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    rs = R[:, :, 0] / nr; rc = R[:, :, 1] / nr
    r0 = np.deg2rad(base_deg)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)

def m5_predict(doy, hour, u, v, var="mwd"):
    'M5 predict.'
    base = pred_M3(doy, hour, var)
    up, vp = wind_anoms(doy, hour, u, v)
    F = build_feats_from_anom(up, vp)
    return apply_res(base, F, W[f"W_v7D_{var}"])

def circ_err(p, a):
    d = np.abs(p - a) % 360
    return np.where(d <= 180, d, 360 - d)

if __name__ == "__main__":
    log('Loading the complete test window from January 2025 to June 2026')
    rec = load_multi([(2025, "1-6"), (2025, "7-12"), (2026, "1-6")])
    log(f"full windowsamples {rec['u'].shape}")
    
    P = np.load(os.path.join(WD, "e1_results", "e1_preds_main.npz"), mmap_mode="r")
    du_wind = float(np.abs(rec["u"] - np.asarray(P["u__"])).max())
    dv_wind = float(np.abs(rec["v"] - np.asarray(P["v__"])).max())
    log(f" inputalignment: max|Δu|={du_wind:.3e} max|Δv|={dv_wind:.3e}")

    report = {"protocol": 'Concatenate and apply lags to 2025H1, 2025H2 and 2026H1. Compare with e1_preds_main.npz.',
              "wind_input_max_delta": {"u": du_wind, "v": dv_wind}, "status": "pending"}
    all_pass = du_wind == 0.0 and dv_wind == 0.0
    for v in DIRS:
        mine = m5_predict(rec["doy"], rec["hour"], rec["u"], rec["v"], v)
        saved = np.asarray(P[f"{v}__M5_v7D"]).astype(np.float32)
        diff = circ_err(mine, saved)
        ok = np.isfinite(rec["true"][v])
        rowmax = np.where(ok, diff, 0).max(axis=1)
        bad = np.where(rowmax > 1e-4)[0]
        mae_mine = float(circ_err(mine, rec["true"][v])[ok].mean())
        mae_saved = float(circ_err(saved, rec["true"][v])[ok].mean())
        report[v] = {"max_circ_diff_deg": float(diff[ok].max()), "n_bad_rows_gt1e-4": int(len(bad)),
                     "n_valid": int(ok.sum()), "mae_mine": mae_mine, "mae_saved": mae_saved}
        print(f"{v}: max_diff={diff[ok].max():.6f}° bad_rows={len(bad)} "
              f"MAE mine={mae_mine:.4f} saved={mae_saved:.4f}")
        all_pass = all_pass and diff[ok].max() < 1e-4
    report["status"] = "passed" if all_pass else "failed"
    json.dump(report, open(os.path.join(OUT, "zero_gate.json"), "w"), indent=1)
    log(f"unperturbed inference check: {report['status']}")
