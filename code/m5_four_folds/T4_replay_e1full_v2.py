# -*- coding: utf-8 -*-
'T4_replay_e1full_v2.py — faithful replay of archived `e1_full_v2.py`'












import os, sys, json, time, gc
import numpy as np
import xarray as xr
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from T4_common import paired_block_stats, circ_err, sha_file

FOLD = sys.argv[1] if len(sys.argv) > 1 else "main"
FOLDS = {
    "main": dict(train=range(2001, 2024), val=2024, test=(2026, "1-6"), save=True),
    "f1":   dict(train=range(2001, 2020), val=2020, test=(2021, "1-6"), save=False),
    "f2":   dict(train=range(2001, 2021), val=2021, test=(2022, "1-6"), save=False),
    "f3":   dict(train=range(2001, 2022), val=2022, test=(2023, "1-6"), save=False),
}
CFG = FOLDS[FOLD]
BASE_MODE = (sys.argv[2] if len(sys.argv) > 2 else os.environ.get("E1V2_BASE", "m3")).lower()
SUFTAG = "_m0" if BASE_MODE == "m0" else ""   

DATA = os.path.abspath(os.environ.get("ERA5_DATA", "./era5_scs"))
WAVES = os.path.join(DATA, "WAVES")
WIND = os.path.join(DATA, "WIND")
OUT = os.path.abspath(os.environ.get("PAPER_M5_OUT", "./m5_results"))
os.makedirs(OUT, exist_ok=True)

DIRS = ["mwd", "mdww", "mdts"]
TRAIN_YEARS = list(CFG["train"])
RECENT_YEARS = list(range(TRAIN_YEARS[-1] - 4, TRAIN_YEARS[-1] + 1))
VAL_YEAR = CFG["val"]
TY, TH = CFG["test"]
TEST_FILES = [(2025, "1-6"), (2025, "7-12"), (2026, "1-6")] if CFG["save"] else [(TY, TH)]

K_DPY, K_DPH = 24, 12
NFEAT = 2 * K_DPY + 2 * K_DPH + 1
RIDGE_V4, RIDGE_RES = 1e-1, 1e-2
N_DOY, N_HOUR = 73, 12
SIG_DAY_BC, SIG_HOUR_BC = 10.0, 3.0
SIG_DAY_WC, SIG_HOUR_WC = 15.0, 4.0
SC_RAW, SC_ANO = 20.0, 10.0
LAGS = [24, 72]
F_C, F_D = 6, 16
LAMBDA_GRID = [1.0, 5.0, 25.0]

T0 = time.time()
_log = open(os.path.join(OUT, f"T4_replay_{FOLD}{SUFTAG}.log"), "w", encoding="utf-8")
def log(m):
    s = f"[{time.time()-T0:6.0f}s][{FOLD}{SUFTAG}] {m}"
    print(s, flush=True); _log.write(s + "\n"); _log.flush()

prb = xr.open_dataset(os.path.join(WAVES, "2001_1-6_waves.nc"))
lat_w = prb["latitude"].values.copy(); lon_w = prb["longitude"].values.copy()
ocean = np.isfinite(prb["swh"].values).any(axis=0)
prb.close()
n_ocean = int(ocean.sum())
jj2, ii2 = np.where(ocean)
prb_u = xr.open_dataset(os.path.join(WIND, "2001_1-6_wind.nc"))
lat_u = prb_u["latitude"].values.copy(); lon_u = prb_u["longitude"].values.copy()
prb_u.close()
lat_idx = np.array([np.argmin(np.abs(lat_u - t)) for t in lat_w])
lon_idx = np.array([np.argmin(np.abs(lon_u - t)) for t in lon_w])
log(f"ocean points {n_ocean} | train {TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} val {VAL_YEAR} test {TY}_{TH} | bias-correction pool {RECENT_YEARS[0]}-{RECENT_YEARS[-1]}")

DOY_BINS = np.linspace(365.25 / (2 * N_DOY), 365.25 - 365.25 / (2 * N_DOY), N_DOY)
HOUR_BINS = np.linspace(24 / (2 * N_HOUR), 24 - 24 / (2 * N_HOUR), N_HOUR)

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

def gauss_bins(doy, hour, sig_d, sig_h):
    dd = np.mod(doy[:, None] - DOY_BINS[None, :] + 365.25 / 2, 365.25) - 365.25 / 2
    wd = np.exp(-dd ** 2 / (2 * sig_d ** 2))
    dh = np.mod(hour[:, None] - HOUR_BINS[None, :] + 12, 24) - 12
    wh = np.exp(-dh ** 2 / (2 * sig_h ** 2))
    return (wd[:, :, None] * wh[:, None, :]).reshape(len(doy), N_DOY * N_HOUR)

def bilin(doy, hour, arr):
    di = np.clip(np.searchsorted(DOY_BINS, doy), 1, N_DOY - 1)
    hi = np.clip(np.searchsorted(HOUR_BINS, hour), 1, N_HOUR - 1)
    fd = np.clip((doy - DOY_BINS[di - 1]) / np.maximum(DOY_BINS[di] - DOY_BINS[di - 1], 1e-6), 0, 1)
    fh = np.clip((hour - HOUR_BINS[hi - 1]) / np.maximum(HOUR_BINS[hi] - HOUR_BINS[hi - 1], 1e-6), 0, 1)
    w00 = ((1 - fd) * (1 - fh))[:, None]; w01 = ((1 - fd) * fh)[:, None]
    w10 = (fd * (1 - fh))[:, None]; w11 = (fd * fh)[:, None]
    return w00 * arr[di - 1, hi - 1] + w01 * arr[di - 1, hi] + w10 * arr[di, hi - 1] + w11 * arr[di, hi]

def year_files(years):
    out = []
    for y in years:
        for h in ["1-6", "7-12"]:
            fw = os.path.join(WAVES, f"{y}_{h}_waves.nc")
            fu = os.path.join(WIND, f"{y}_{h}_wind.nc")
            if os.path.exists(fw):
                out.append((y, h, fw, fu if os.path.exists(fu) else None))
    return out

def load_pair(fw, fu):
    ds = xr.open_dataset(fw)
    t = pd.DatetimeIndex(ds["time"].values)
    rec = {"doy": t.dayofyear.values.astype(float), "hour": t.hour.values.astype(float),
           "year": t.year.values, "month": t.month.values,
           "true": {v: ds[v].values[:, ocean].astype(np.float32) for v in DIRS}}
    ds.close()
    if fu is not None:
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
    rec["times"] = t[isel].values if fu is not None else t.values
    return rec

def accum(XtX, Xty_s, Xty_c, F, rs, rc, ok):
    sw = np.sqrt(ok.astype(np.float32))
    Fw = F * sw[..., None]
    XtX += np.einsum('tnf,tng->nfg', Fw, Fw)
    Xty_s += np.einsum('tnf,tn->nf', Fw, rs * sw)
    Xty_c += np.einsum('tnf,tn->nf', Fw, rc * sw)

def solve_ridge(XtX, s, c, lam):
    n, f, _ = XtX.shape
    W = np.zeros((n, f, 2), np.float32)
    A = XtX + lam * np.eye(f)[None]
    for k in range(n):
        try:
            W[k, :, 0] = np.linalg.solve(A[k], s[k])
            W[k, :, 1] = np.linalg.solve(A[k], c[k])
        except np.linalg.LinAlgError:
            W[k, -1, 1] = 1.0
    return W

def circ_mae(p, a):
    e = circ_err(p, a); ok = np.isfinite(a)
    return float(e[ok].mean())

# PASS 1
log("PASS 1")
XtX_h = np.zeros((NFEAT, NFEAT))
Xty_h = {v: np.zeros((NFEAT, n_ocean, 2)) for v in DIRS}
clim_s = {v: np.zeros((N_DOY * N_HOUR, n_ocean)) for v in DIRS}
clim_c = {v: np.zeros((N_DOY * N_HOUR, n_ocean)) for v in DIRS}
clim_w = {v: np.zeros((N_DOY * N_HOUR, n_ocean)) for v in DIRS}
wclim = np.zeros((N_DOY * N_HOUR, n_ocean, 3))
files_tr = year_files(TRAIN_YEARS)
train_files_used = [(y, h) for y, h, fw, fu in files_tr]
for y, h, fw, fu in files_tr:
    rec = load_pair(fw, fu)
    X = build_X(rec["doy"], rec["hour"])
    XtX_h += X.T @ X
    Wt = gauss_bins(rec["doy"], rec["hour"], SIG_DAY_BC, SIG_HOUR_BC)
    Ww = gauss_bins(rec["doy"], rec["hour"], SIG_DAY_WC, SIG_HOUR_WC)
    wclim[:, :, 0] += Ww.T @ rec["u"]; wclim[:, :, 1] += Ww.T @ rec["v"]
    wclim[:, :, 2] += Ww.T @ np.ones_like(rec["u"])
    for v in DIRS:
        a = rec["true"][v]; ok = np.isfinite(a).astype(np.float32)
        rad = np.deg2rad(np.where(ok > 0, a, 0.0))
        s = np.sin(rad) * ok; c = np.cos(rad) * ok
        Xty_h[v][:, :, 0] += X.T @ s; Xty_h[v][:, :, 1] += X.T @ c
        clim_s[v] += Wt.T @ s; clim_c[v] += Wt.T @ c; clim_w[v] += Wt.T @ ok
    del rec, X, Wt, Ww; gc.collect()
W_h = {v: np.linalg.solve(XtX_h + RIDGE_V4 * np.eye(NFEAT),
                          Xty_h[v].reshape(NFEAT, -1)).reshape(NFEAT, n_ocean, 2) for v in DIRS}
M0_tab = {v: ((clim_s[v] / np.maximum(clim_w[v], 1e-6)).reshape(N_DOY, N_HOUR, n_ocean),
              (clim_c[v] / np.maximum(clim_w[v], 1e-6)).reshape(N_DOY, N_HOUR, n_ocean)) for v in DIRS}
wind_clim = (wclim[:, :, :2] / np.maximum(wclim[:, :, 2:3], 1e-6)).reshape(N_DOY, N_HOUR, n_ocean, 2).astype(np.float32)
del clim_s, clim_c, clim_w, wclim, XtX_h, Xty_h; gc.collect()
log('P1 Complete')

def pred_harm(doy, hour, v):
    X = build_X(doy, hour)
    s = X @ W_h[v][:, :, 0]; c = X @ W_h[v][:, :, 1]
    return np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)

def pred_M0(doy, hour, v):
    bs, bc = M0_tab[v]
    s = bilin(doy, hour, bs.astype(np.float32)); c = bilin(doy, hour, bc.astype(np.float32))
    return np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)

# PASS 2
log('PASS 2: bias-correction pool')
pool_d, pool_h = [], []
pool_rs = {v: [] for v in DIRS}; pool_rc = {v: [] for v in DIRS}
for y, h, fw, fu in year_files(RECENT_YEARS):
    rec = load_pair(fw, None)
    pool_d.append(rec["doy"]); pool_h.append(rec["hour"])
    for v in DIRS:
        a = rec["true"][v]; ok = np.isfinite(a)
        p = pred_harm(rec["doy"], rec["hour"], v)
        dth = np.arctan2(np.sin(np.deg2rad(np.where(ok, a, 0) - p)),
                         np.cos(np.deg2rad(np.where(ok, a, 0) - p)))
        pool_rs[v].append((np.sin(dth) * ok).astype(np.float32))
        pool_rc[v].append((np.cos(dth) * ok).astype(np.float32))
    del rec; gc.collect()
doy_all = np.concatenate(pool_d); hour_all = np.concatenate(pool_h)
Wt_pool = gauss_bins(doy_all, hour_all, SIG_DAY_BC, SIG_HOUR_BC)
ws_pool = Wt_pool.T @ np.ones(len(doy_all))
BC_tab = {}
for v in DIRS:
    bs = (Wt_pool.T @ np.concatenate(pool_rs[v])) / np.maximum(ws_pool[:, None], 1e-6)
    bc = (Wt_pool.T @ np.concatenate(pool_rc[v])) / np.maximum(ws_pool[:, None], 1e-6)
    BC_tab[v] = (bs.reshape(N_DOY, N_HOUR, n_ocean), bc.reshape(N_DOY, N_HOUR, n_ocean))
del pool_d, pool_h, pool_rs, pool_rc, doy_all, hour_all, Wt_pool; gc.collect()
log('P2 Complete')

def pred_M2(doy, hour, v):
    a0 = pred_harm(doy, hour, v)
    bs, bc = BC_tab[v]
    rs = bilin(doy, hour, bs.astype(np.float32)); rc = bilin(doy, hour, bc.astype(np.float32))
    n = np.sqrt(rs ** 2 + rc ** 2 + 1e-12); rs /= n; rc /= n
    r0 = np.deg2rad(a0)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)

def base_pred(doy, hour, v):
    'Base pred.'
    return pred_M0(doy, hour, v) if BASE_MODE == "m0" else pred_M3(doy, hour, v)

def interp_windclim(doy, hour):
    di = np.clip(np.searchsorted(DOY_BINS, doy), 1, N_DOY - 1)
    hi = np.clip(np.searchsorted(HOUR_BINS, hour), 1, N_HOUR - 1)
    fd = np.clip((doy - DOY_BINS[di - 1]) / np.maximum(DOY_BINS[di] - DOY_BINS[di - 1], 1e-6), 0, 1)
    fh = np.clip((hour - HOUR_BINS[hi - 1]) / np.maximum(HOUR_BINS[hi] - HOUR_BINS[hi - 1], 1e-6), 0, 1)
    w00 = ((1 - fd) * (1 - fh))[:, None, None]; w01 = ((1 - fd) * fh)[:, None, None]
    w10 = (fd * (1 - fh))[:, None, None]; w11 = (fd * fh)[:, None, None]
    return (w00 * wind_clim[di - 1, hi - 1] + w01 * wind_clim[di - 1, hi]
            + w10 * wind_clim[di, hi - 1] + w11 * wind_clim[di, hi]).astype(np.float32)

def climwind_feats(uv):
    un = uv[:, :, 0] / SC_RAW; vn = uv[:, :, 1] / SC_RAW
    return np.stack([un, vn, un ** 2, vn ** 2, un * vn, np.ones_like(un)], axis=-1).astype(np.float32)

# PASS 3
log("PASS 3 v6")
m_v6 = {"XtX": {v: np.zeros((n_ocean, 6, 6)) for v in DIRS},
        "s": {v: np.zeros((n_ocean, 6)) for v in DIRS},
        "c": {v: np.zeros((n_ocean, 6)) for v in DIRS}}
for y, h, fw, fu in files_tr:
    rec = load_pair(fw, fu)
    F = climwind_feats(interp_windclim(rec["doy"], rec["hour"]))
    for v in DIRS:
        a = rec["true"][v]; ok = np.isfinite(a)
        p = pred_M2(rec["doy"], rec["hour"], v)
        dth = np.arctan2(np.sin(np.deg2rad(np.where(ok, a, 0) - p)),
                         np.cos(np.deg2rad(np.where(ok, a, 0) - p)))
        accum(m_v6["XtX"][v], m_v6["s"][v], m_v6["c"][v], F, np.sin(dth), np.cos(dth), ok)
    del rec, F; gc.collect()
W_v6 = {v: solve_ridge(m_v6["XtX"][v], m_v6["s"][v], m_v6["c"][v], RIDGE_RES) for v in DIRS}
log('P3 Complete')

def pred_M3(doy, hour, v):
    a2 = pred_M2(doy, hour, v)
    F = climwind_feats(interp_windclim(doy, hour))
    R = np.einsum('tnf,nfq->tnq', F, W_v6[v])
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    rs = R[:, :, 0] / nr; rc = R[:, :, 1] / nr
    r0 = np.deg2rad(a2)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)

# PASS 4
log("PASS 4 v7")
def new_moments(fdim):
    return {"XtX": {v: np.zeros((n_ocean, fdim, fdim)) for v in DIRS},
            "s": {v: np.zeros((n_ocean, fdim)) for v in DIRS},
            "c": {v: np.zeros((n_ocean, fdim)) for v in DIRS}}
momC, momD = new_moments(F_C), new_moments(F_D)
momR = new_moments(F_C)          
tail_u = tail_v = None
for y, h, fw, fu in files_tr:
    rec = load_pair(fw, fu)
    uv = interp_windclim(rec["doy"], rec["hour"])
    up = ((rec["u"] - uv[:, :, 0]) / SC_ANO).astype(np.float32)
    vp = ((rec["v"] - uv[:, :, 1]) / SC_ANO).astype(np.float32)
    fC = np.stack([up, vp, up ** 2, vp ** 2, up * vp, np.ones_like(up)], axis=-1).astype(np.float32)
    fDL = [fC]
    for L in LAGS:
        uL = np.roll(up, L, axis=0); vL = np.roll(vp, L, axis=0)
        if tail_u is not None and tail_u.shape == up[-72:].shape:
            uL[:L] = tail_u[72 - L:72]; vL[:L] = tail_v[72 - L:72]
        else:
            uL[:L] = up[0]; vL[:L] = vp[0]
        fDL.append(np.stack([uL, vL, uL ** 2, vL ** 2, uL * vL], axis=-1))
    fD = np.concatenate(fDL, axis=-1).astype(np.float32)
    uraw = (rec["u"] / SC_RAW).astype(np.float32); vraw = (rec["v"] / SC_RAW).astype(np.float32)
    fRaw = np.stack([uraw, vraw, uraw ** 2, vraw ** 2, uraw * vraw, np.ones_like(uraw)],
                    axis=-1).astype(np.float32)
    for v in DIRS:
        a = rec["true"][v]; ok = np.isfinite(a)
        p = base_pred(rec["doy"], rec["hour"], v)
        dth = np.arctan2(np.sin(np.deg2rad(np.where(ok, a, 0) - p)),
                         np.cos(np.deg2rad(np.where(ok, a, 0) - p)))
        rs, rc = np.sin(dth), np.cos(dth)
        accum(momC["XtX"][v], momC["s"][v], momC["c"][v], fC, rs, rc, ok)
        accum(momD["XtX"][v], momD["s"][v], momD["c"][v], fD, rs, rc, ok)
        accum(momR["XtX"][v], momR["s"][v], momR["c"][v], fRaw, rs, rc, ok)
    tail_u = up[-72:].copy(); tail_v = vp[-72:].copy()
    del rec, uv, up, vp, fC, fD, fDL, fRaw, uraw, vraw; gc.collect()
log('P4 Complete')

def build_feats(doy, hour, u, v, variant, tail=None):
    uv = interp_windclim(doy, hour)
    if variant == "raw":
        un = (u / SC_RAW).astype(np.float32); vn = (v / SC_RAW).astype(np.float32)
        return np.stack([un, vn, un ** 2, vn ** 2, un * vn, np.ones_like(un)], axis=-1).astype(np.float32)
    up = ((u - uv[:, :, 0]) / SC_ANO).astype(np.float32)
    vp = ((v - uv[:, :, 1]) / SC_ANO).astype(np.float32)
    fC = np.stack([up, vp, up ** 2, vp ** 2, up * vp, np.ones_like(up)], axis=-1)
    if variant == "C":
        return fC.astype(np.float32)
    fDL = [fC]
    for L in LAGS:
        uL = np.roll(up, L, axis=0); vL = np.roll(vp, L, axis=0)
        uL[:L] = up[0]; vL[:L] = vp[0]
        fDL.append(np.stack([uL, vL, uL ** 2, vL ** 2, uL * vL], axis=-1))
    return np.concatenate(fDL, axis=-1).astype(np.float32)

def apply_res(base_deg, F, W):
    R = np.einsum('tnf,nfq->tnq', F, W)
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    rs = R[:, :, 0] / nr; rc = R[:, :, 1] / nr
    r0 = np.deg2rad(base_deg)
    return np.mod(np.rad2deg(np.arctan2(np.sin(r0) * rc + np.cos(r0) * rs,
                                        np.cos(r0) * rc - np.sin(r0) * rs)), 360.0).astype(np.float32)


log("PASS 5a val")
VAS = ["C", "D", "raw"]
lam_mae = {va: {lam: {v: [] for v in DIRS} for lam in LAMBDA_GRID} for va in VAS}
for y, h, fw, fu in year_files([VAL_YEAR]):
    rec = load_pair(fw, fu)
    feats = {va: build_feats(rec["doy"], rec["hour"], rec["u"], rec["v"], va) for va in VAS}
    bases = {v: pred_M3(rec["doy"], rec["hour"], v) for v in DIRS}
    for va in VAS:
        for lam in LAMBDA_GRID:
            for v in DIRS:
                mom = {"C": momC, "D": momD, "raw": momR}[va]
                W = solve_ridge(mom["XtX"][v], mom["s"][v], mom["c"][v], lam)
                lam_mae[va][lam][v].append(circ_mae(apply_res(bases[v], feats[va], W), rec["true"][v]))
    del rec, feats, bases; gc.collect()
best_lam = {}
for va in VAS:
    for v in DIRS:
        means = {lam: float(np.mean(lam_mae[va][lam][v])) for lam in LAMBDA_GRID}
        best_lam[f"{va}/{v}"] = min(means, key=means.get)
MOM = {"C": momC, "D": momD, "raw": momR}
W_v7 = {va: {v: solve_ridge(MOM[va]["XtX"][v], MOM[va]["s"][v], MOM[va]["c"][v],
                            best_lam[f"{va}/{v}"]) for v in DIRS} for va in VAS}
log(f"λ: {best_lam}")


log('PASS 5b Test')
def load_multi(pairs):
    parts = []
    for (yy, hh) in pairs:
        fw = os.path.join(WAVES, f"{yy}_{hh}_waves.nc")
        fu = os.path.join(WIND, f"{yy}_{hh}_wind.nc")
        if not os.path.exists(fw) or not os.path.exists(fu):
            continue
        parts.append(load_pair(fw, fu))
    out = {}
    for k in ["doy", "hour", "year", "month", "times"]:
        out[k] = np.concatenate([p[k] for p in parts])
    out["true"] = {v: np.concatenate([p["true"][v] for p in parts]) for v in DIRS}
    out["u"] = np.concatenate([p["u"] for p in parts])
    out["v"] = np.concatenate([p["v"] for p in parts])
    return out

rec = load_multi(TEST_FILES)
months = rec["month"]
MODELS = ["M0_clim", "M1_harm", "M2_v4", "M3_v6", "M4_v7C", "M5_v7D", "M6_raw"]
preds = {}
for v in DIRS:
    preds[(v, "M0_clim")] = pred_M0(rec["doy"], rec["hour"], v)
    preds[(v, "M1_harm")] = pred_harm(rec["doy"], rec["hour"], v)
    preds[(v, "M2_v4")] = pred_M2(rec["doy"], rec["hour"], v)
    preds[(v, "M3_v6")] = pred_M3(rec["doy"], rec["hour"], v)
    base = preds[(v, "M0_clim")] if BASE_MODE == "m0" else preds[(v, "M3_v6")]
    for va, mdl in [("C", "M4_v7C"), ("D", "M5_v7D"), ("raw", "M6_raw")]:
        F = build_feats(rec["doy"], rec["hour"], rec["u"], rec["v"], va)
        preds[(v, mdl)] = apply_res(base, F, W_v7[va][v])

results = {"fold": FOLD, "base_mode": BASE_MODE, "train": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}",
           "val": VAL_YEAR, "test": f"{TY}_{TH}",
           "best_lam": best_lam, "overall": {}, "monthly": {}, "season": {}}
for v in DIRS:
    a = rec["true"][v]
    for mdl in MODELS:
        e = circ_err(preds[(v, mdl)], a); ok = np.isfinite(a)
        results["overall"][f"{v}/{mdl}"] = {"mae": float(e[ok].mean()),
                                            "hit20": float((e[ok] <= 20).mean() * 100),
                                            "hit40": float((e[ok] <= 40).mean() * 100)}
for mo in sorted(set(months)):
    m = months == mo
    for v in DIRS:
        a = rec["true"][v][m]
        for mdl in MODELS:
            e = circ_err(preds[(v, mdl)][m], a); ok = np.isfinite(a)
            results["monthly"].setdefault(f"{int(mo):02d}", {})[f"{v}/{mdl}"] = float(e[ok].mean())
for name, mm in [("winter_123", [1, 2, 3]), ("transition_45", [4, 5]), ("summer_6", [6])]:
    m = np.isin(months, mm)
    if m.sum() == 0:
        continue
    for v in DIRS:
        a = rec["true"][v][m]
        for mdl in MODELS:
            e = circ_err(preds[(v, mdl)][m], a); ok = np.isfinite(a)
            results["season"].setdefault(name, {})[f"{v}/{mdl}"] = float(e[ok].mean())

# ---- T4 additions (4): asset provenance + CIs for every fold + what-if fixed table ----
results["t4_asset_years"] = {
    "M0_tab(M0_clim)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1, all training years; per-variable valid-count weights; unnormalised sin/cos)",
    "W_h(M1_harm)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1; ridge 0.1; K_DPY=24, K_DPH=12)",
    "wind_clim": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1; kernel 15 d / 4 h)",
    "BC_tab(M2_v4)": f"{RECENT_YEARS[0]}-{RECENT_YEARS[-1]} (PASS 2 RECENT_YEARS = last 5 training years; kernel 10 d / 3 h)",
    "W_v6(M3_v6)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 3; ridge 1e-2)",
    "W_v7C/W_v7D/W_v7raw(M4/M5/M6)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 4); lambda selected on val {VAL_YEAR} from {LAMBDA_GRID}",
    "SC_RAW/SC_ANO": "fixed constants 20.0 / 10.0 (not data-derived)",
    "EOF/PCA": "not used in e1_full_v2.py",
    "train_files_used": train_files_used,
    "val_files_used": [(y, h) for y, h, fw, fu in year_files([VAL_YEAR])],
    "test_files": TEST_FILES,
}
yy = rec["year"]; dd = np.round(rec["doy"]).astype(int)
day_key = yy * 1000 + dd
results["test_window"] = {"n_rows": int(len(months)), "first": str(pd.DatetimeIndex(rec["times"])[0]), "last": str(pd.DatetimeIndex(rec["times"])[-1]),
                          "n_days": int(len(np.unique(day_key)))}
ci = {}
for v in DIRS:
    a = rec["true"][v]
    ok_all = np.isfinite(a)
    e6 = circ_err(preds[(v, "M0_clim" if BASE_MODE == "m0" else "M3_v6")], a)
    e7 = circ_err(preds[(v, "M5_v7D")], a)
    # verbatim daily-block bootstrap (rng seed 7, 1000)
    rng = np.random.default_rng(7)
    uniq = np.unique(day_key)
    blk_idx = {d: np.where(day_key == d)[0] for d in uniq}
    diffs, m6s, m7s = [], [], []
    for _ in range(1000):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([blk_idx[d] for d in sel])
        ok = ok_all[idx]
        m6s.append(e6[idx][ok].mean()); m7s.append(e7[idx][ok].mean())
        diffs.append(e6[idx][ok].mean() - e7[idx][ok].mean())
    ci[v] = {"v6_mae": [float(np.percentile(m6s, 2.5)), float(np.percentile(m6s, 97.5))],
             "v7D_mae": [float(np.percentile(m7s, 2.5)), float(np.percentile(m7s, 97.5))],
             "gain": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    # 7-day / 14-day paired block stats (paper main protocol), anchor = absolute hour index of 2001-01-01 00
    d_flat = (e6 - e7)[ok_all].astype(np.float64)
    t_abs = ((pd.DatetimeIndex(rec["times"]) - pd.Timestamp("2001-01-01 00:00")) / pd.Timedelta(hours=1)).values.astype(np.int64)
    idx = np.broadcast_to(t_abs[:, None], ok_all.shape)[ok_all]
    ci[v]["paired_7day_5000"] = paired_block_stats(d_flat, idx, 168, 0, 5000, 2026110406)
    ci[v]["paired_7day_20000"] = paired_block_stats(d_flat, idx, 168, 0, 20000, 2026110406)
    ci[v]["paired_14day_5000"] = paired_block_stats(d_flat, idx, 336, 0, 5000, 2026111406)
    log(f"  CI {v}: daily [{ci[v]['gain'][0]:.2f},{ci[v]['gain'][1]:.2f}]  7d [{ci[v]['paired_7day_5000']['ci95'][0]:.2f},{ci[v]['paired_7day_5000']['ci95'][1]:.2f}]")
results["bootstrap_ci"] = ci
# what-if: fixed 2019-2023 table (e53_build_m0.py) on this fold's test window
M0T = np.load(os.environ.get("PAPER_M5_LEGACY_M0", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../model_assets/scs_feature_source/models/m0_table.npz")))
wif = {}
for v in DIRS:
    s = bilin(rec["doy"], rec["hour"], M0T[f"m0_s_{v}"].astype(np.float32)); c = bilin(rec["doy"], rec["hour"], M0T[f"m0_c_{v}"].astype(np.float32))
    p = np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)
    a = rec["true"][v]; ok = np.isfinite(a)
    wif[v] = {"mae_fixed_table_2019_2023": float(circ_err(p, a)[ok].mean()),
              "mae_fold_internal_M0": float(circ_err(preds[(v, "M0_clim")], a)[ok].mean()),
              "fixed_table_contains_test_years": bool(TY >= 2019 and TY <= 2023)}
results["whatif_fixed_m0_table_2019_2023"] = wif

np.savez_compressed(os.path.join(OUT, f"T4_replay_preds_{FOLD}{SUFTAG}.npz"),
                    ocean=ocean, lat=lat_w, lon=lon_w, month=months, year=rec["year"], doy=rec["doy"], hour=rec["hour"],
                    times=np.asarray(pd.DatetimeIndex(rec["times"]).values),
                    **{f"{v}__{mdl}": preds[(v, mdl)] for v in DIRS for mdl in MODELS},
                    **{f"true__{v}": rec["true"][v] for v in DIRS},
                    **{"u__": rec["u"], "v__": rec["v"]})
np.savez_compressed(os.path.join(OUT, f"T4_replay_weights_{FOLD}{SUFTAG}.npz"),
                    lat=lat_w, lon=lon_w, ocean=ocean, k_dpy=K_DPY, k_dph=K_DPH, n_feat=NFEAT,
                    doy_bins=DOY_BINS, hour_bins=HOUR_BINS, sc_raw=SC_RAW, sc_ano=SC_ANO, lags=np.array(LAGS),
                    **{f"W_h_{v}": W_h[v] for v in DIRS}, **{f"BC_s_{v}": BC_tab[v][0] for v in DIRS},
                    **{f"BC_c_{v}": BC_tab[v][1] for v in DIRS}, **{f"W_v6_{v}": W_v6[v] for v in DIRS},
                    wind_clim=wind_clim, **{f"W_v7C_{v}": W_v7["C"][v] for v in DIRS},
                    **{f"W_v7D_{v}": W_v7["D"][v] for v in DIRS},
                    best_lam=np.array([best_lam[f"D/{v}"] for v in DIRS]),
                    train_years=np.array(TRAIN_YEARS), recent_years=np.array(RECENT_YEARS), val_year=np.array(VAL_YEAR),
                    test_ty=np.array(TY))
with open(os.path.join(OUT, f"T4_replay_{FOLD}{SUFTAG}.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print(f"\n[{FOLD}{SUFTAG}] overall MAE:")
for v in DIRS:
    print(f"  {v}: " + "  ".join(f"{mdl}={results['overall'][f'{v}/{mdl}']['mae']:.2f}°" for mdl in MODELS))
log('Complete')
_log.close()
