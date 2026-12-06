# -*- coding: utf-8 -*-
'C3 replay m0 fixed.'



















import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, json, time, gc, hashlib, csv
import numpy as np
import xarray as xr
import pandas as pd

FOLD = sys.argv[1] if len(sys.argv) > 1 else "main"
FOLDS = {
    "main": dict(train=range(2001, 2024), val=2024, test=(2026, "1-6"), save=True),
    "f1":   dict(train=range(2001, 2020), val=2020, test=(2021, "1-6"), save=False),
    "f2":   dict(train=range(2001, 2021), val=2021, test=(2022, "1-6"), save=False),
    "f3":   dict(train=range(2001, 2022), val=2022, test=(2023, "1-6"), save=False),
}
CFG = FOLDS[FOLD]
BASE_MODE = "m0"                       # this replay is about the m0 lineage (Table 10 / Fig 11 / Fig 12 / 5.3.3)
SUFTAG = "_m0"

DATA = os.path.abspath(os.environ.get("ERA5_DATA", "./era5_scs"))
WAVES = os.path.join(DATA, "WAVES")
WIND = os.path.join(DATA, "WIND")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
E1 = os.path.join(ROOT, "evidence", "scs_m5", "fold_reference")
T4 = os.path.join(ROOT, '_second_revision_R2_20261201', 'T4_M5_four_folds')
OUT = os.path.abspath(os.environ.get("PAPER_M5_OUT", "./m5_results"))
os.makedirs(OUT, exist_ok=True)

DIRS = ["mwd", "mdww", "mdts"]
TRAIN_YEARS = list(CFG["train"])
RECENT_YEARS = list(range(TRAIN_YEARS[-1] - 4, TRAIN_YEARS[-1] + 1))     # archived L36: last 5 training years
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
_log = open(os.path.join(OUT, f"C3_replay_{FOLD}{SUFTAG}fix.log"), "w", encoding="utf-8")
def log(m):
    s = f"[{time.time()-T0:6.0f}s][{FOLD}{SUFTAG}fix] {m}"
    print(s, flush=True); _log.write(s + "\n"); _log.flush()

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()

def circ_err(p, a):
    d = np.abs(p - a) % 360
    return np.where(d <= 180, d, 360 - d)

# ---- verbatim copy of paired_block_stats (_m5_ws_main.py L25-59 == _a5v3_wind_tool_20261104/01_tools/paired_block_statistics.py) ----
def weighted_block_totals(diff, blocks):
    diff = np.asarray(diff, dtype=np.float64); blocks = np.asarray(blocks)
    unique, inverse = np.unique(blocks, return_inverse=True)
    return unique, np.bincount(inverse, weights=diff), np.bincount(inverse)

def paired_block_stats(diff, issue_idx, block_hours=168, anchor_idx=210384, nboot=5000, seed=20261104, valid=None):
    diff = np.asarray(diff, dtype=np.float64); issue = np.asarray(issue_idx, dtype=np.int64)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool); diff, issue = diff[mask], issue[mask]
    blocks = (issue - anchor_idx) // block_hours
    ids, sums, counts = weighted_block_totals(diff, blocks)
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    boot = np.empty(nboot, dtype=np.float64)
    for lo in range(0, nboot, 1000):
        hi = min(nboot, lo + 1000)
        ix = rng.integers(0, len(ids), size=(hi - lo, len(ids)))
        boot[lo:hi] = sums[ix].sum(1) / counts[ix].sum(1)
    p = min(1.0, 2 * (min(np.count_nonzero(boot <= 0), np.count_nonzero(boot >= 0)) + 1) / (nboot + 1))
    return dict(mean_difference=point, ci95=np.percentile(boot, [2.5, 97.5]).tolist(), p_raw_add_one=p,
                n=int(counts.sum()), n_blocks=len(ids), nboot=nboot, block_hours=block_hours,
                anchor_issue_idx=int(anchor_idx), seed=seed, min_resolvable_p=2 / (nboot + 1))

prb = xr.open_dataset(os.path.join(WAVES, "2001_1-6_waves.nc"))
lat_w = prb["latitude"].values.copy(); lon_w = prb["longitude"].values.copy()
ocean = np.isfinite(prb["swh"].values).any(axis=0)
prb.close()
n_ocean = int(ocean.sum())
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

# PASS 1  (verbatim: M0_tab, W_h, wind_clim from ALL training years)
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

# PASS 2  (verbatim: BC_tab from RECENT_YEARS = last 5 training years; belongs to the analytical chain M1→M2→M3 only)
log('PASS 2: bias-correction pool')
pool_d, pool_h = [], []
pool_rs = {v: [] for v in DIRS}; pool_rc = {v: [] for v in DIRS}
bc_files_used = []
for y, h, fw, fu in year_files(RECENT_YEARS):
    rec = load_pair(fw, None)
    bc_files_used.append((y, h))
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

# PASS 3  (verbatim: W_v6 from all training years; analytical chain only)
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

# PASS 4  (verbatim: training moments of M4/M5/M6 on residuals wrap(a − base_pred); base_pred = M0 in m0 mode)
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

# PASS 5a: λ selection on the validation year — evaluated under BOTH bases
#   (a) "M3": archived L353 verbatim (validation base fixed to pred_M3, independent of BASE_MODE)
#   (b) "M0": corrected — validation base = base_pred = the same fold-internal M0 table used by training and testing
log("PASS 5a val (a) M3-base verbatim | (b) M0-base corrected")
VAS = ["C", "D", "raw"]
MOM = {"C": momC, "D": momD, "raw": momR}
W_all = {va: {lam: {v: solve_ridge(MOM[va]["XtX"][v], MOM[va]["s"][v], MOM[va]["c"][v], lam) for v in DIRS}
              for lam in LAMBDA_GRID} for va in VAS}
BASES = ["M3", "M0"]
lam_mae = {b: {va: {lam: {v: [] for v in DIRS} for lam in LAMBDA_GRID} for va in VAS} for b in BASES}
lam_pool = {b: {va: {lam: {v: np.zeros(2) for v in DIRS} for lam in LAMBDA_GRID} for va in VAS} for b in BASES}
base_mae = {mdl: {v: [] for v in DIRS} for mdl in ["M0_clim", "M1_harm", "M2_v4", "M3_v6"]}
base_pool = {mdl: {v: np.zeros(2) for v in DIRS} for mdl in ["M0_clim", "M1_harm", "M2_v4", "M3_v6"]}
val_files_used = []
for y, h, fw, fu in year_files([VAL_YEAR]):
    val_files_used.append((y, h))
    rec = load_pair(fw, fu)
    feats = {va: build_feats(rec["doy"], rec["hour"], rec["u"], rec["v"], va) for va in VAS}
    bases = {"M3": {v: pred_M3(rec["doy"], rec["hour"], v) for v in DIRS},     # archived L353 (verbatim)
             "M0": {v: pred_M0(rec["doy"], rec["hour"], v) for v in DIRS}}     # corrected: == base_pred in m0 mode
    base_arr = {"M0_clim": bases["M0"], "M1_harm": {v: pred_harm(rec["doy"], rec["hour"], v) for v in DIRS},
                "M2_v4": {v: pred_M2(rec["doy"], rec["hour"], v) for v in DIRS}, "M3_v6": bases["M3"]}
    for mdl in base_mae:
        for v in DIRS:
            base_mae[mdl][v].append(circ_mae(base_arr[mdl][v], rec["true"][v]))
            e = circ_err(base_arr[mdl][v], rec["true"][v]); ok = np.isfinite(rec["true"][v])
            base_pool[mdl][v] += [e[ok].astype(np.float64).sum(), int(ok.sum())]
    for va in VAS:
        for lam in LAMBDA_GRID:
            for v in DIRS:
                W = W_all[va][lam][v]
                for b in BASES:
                    p = apply_res(bases[b][v], feats[va], W)
                    lam_mae[b][va][lam][v].append(circ_mae(p, rec["true"][v]))
                    e = circ_err(p, rec["true"][v]); ok = np.isfinite(rec["true"][v])
                    lam_pool[b][va][lam][v] += [e[ok].astype(np.float64).sum(), int(ok.sum())]
    del rec, feats, bases; gc.collect()

val_selection = {}
best_lam = {"M3": {}, "M0": {}}
for b in BASES:
    for va in VAS:
        for v in DIRS:
            key = f"{va}/{v}"
            means = {str(lam): float(np.mean(lam_mae[b][va][lam][v])) for lam in LAMBDA_GRID}
            pooled = {str(lam): float(lam_pool[b][va][lam][v][0] / lam_pool[b][va][lam][v][1]) for lam in LAMBDA_GRID}
            best = min(means, key=means.get)                       # archived rule: mean of per-file MAE, first argmin
            best_lam[b][key] = float(best)
            val_selection[f"{b}/{key}"] = {
                "argmin_lambda": float(best), "argmin_rule": "mean of per-half-year-file MAE; first minimum (archived L364-365)",
                "mae_mean_of_files": means, "mae_pooled": pooled, "argmin_lambda_pooled": float(min(pooled, key=pooled.get)),
                "mae_per_file": {str(lam): lam_mae[b][va][lam][v] for lam in LAMBDA_GRID},
                "gap_to_next": float(sorted(means.values())[1] - sorted(means.values())[0]) if len(set(means.values())) > 1 else 0.0}
val_base = {mdl: {v: {"mae_mean_of_files": float(np.mean(base_mae[mdl][v])), "mae_per_file": base_mae[mdl][v],
                     "mae_pooled": float(base_pool[mdl][v][0] / base_pool[mdl][v][1]), "n_valid": int(base_pool[mdl][v][1])}
              for v in DIRS} for mdl in base_mae}
lam_changed = {f"{va}/{v}": (best_lam["M0"][f"{va}/{v}"] != best_lam["M3"][f"{va}/{v}"]) for va in VAS for v in DIRS}
log(f"λ (a) M3-base archived : {best_lam['M3']}")
log(f"λ (b) M0-base corrected: {best_lam['M0']}")
log(f"λ changed: {lam_changed}")

W_v7 = {"M3": {va: {v: W_all[va][best_lam['M3'][f'{va}/{v}']][v] for v in DIRS} for va in VAS},
        "M0": {va: {v: W_all[va][best_lam['M0'][f'{va}/{v}']][v] for v in DIRS} for va in VAS}}
del W_all; gc.collect()

# PASS 5b: test (verbatim; frozen weights use the corrected selection (b))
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
preds_orig = {}
for v in DIRS:
    preds[(v, "M0_clim")] = pred_M0(rec["doy"], rec["hour"], v)
    preds[(v, "M1_harm")] = pred_harm(rec["doy"], rec["hour"], v)
    preds[(v, "M2_v4")] = pred_M2(rec["doy"], rec["hour"], v)
    preds[(v, "M3_v6")] = pred_M3(rec["doy"], rec["hour"], v)
    base = preds[(v, "M0_clim")] if BASE_MODE == "m0" else preds[(v, "M3_v6")]
    for va, mdl in [("C", "M4_v7C"), ("D", "M5_v7D"), ("raw", "M6_raw")]:
        F = build_feats(rec["doy"], rec["hour"], rec["u"], rec["v"], va)
        preds[(v, mdl)] = apply_res(base, F, W_v7["M0"][va][v])
        if lam_changed[f"{va}/{v}"]:
            preds_orig[(v, mdl)] = apply_res(base, F, W_v7["M3"][va][v])
    del base; gc.collect()
del rec["u"], rec["v"]; gc.collect()

results = {"fold": FOLD, "base_mode": BASE_MODE, "train": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}",
           "val": VAL_YEAR, "test": f"{TY}_{TH}", "test_files": [list(t) for t in TEST_FILES],
           "recent_years_bc": f"{RECENT_YEARS[0]}-{RECENT_YEARS[-1]}",
           "lambda_grid": LAMBDA_GRID,
           "best_lam": dict(best_lam["M0"]),                       # selection used for the frozen evaluation (corrected)
           "best_lam_archived_M3base": dict(best_lam["M3"]),      # what the archived code would select
           "lambda_changed": lam_changed,
           "val_selection": val_selection, "val_base_only": val_base,
           "overall": {}, "monthly": {}, "season": {}}
for v in DIRS:
    a = rec["true"][v]
    for mdl in MODELS:
        e = circ_err(preds[(v, mdl)], a); ok = np.isfinite(a)
        results["overall"][f"{v}/{mdl}"] = {"mae": float(e[ok].mean()), "hit20": float((e[ok] <= 20).mean() * 100),
                                            "hit40": float((e[ok] <= 40).mean() * 100), "n_valid": int(ok.sum())}
    for (vv, mdl), p in preds_orig.items():
        if vv != v:
            continue
        e = circ_err(p, a); ok = np.isfinite(a)
        results.setdefault("overall_archived_lambda", {})[f"{v}/{mdl}"] = {
            "mae": float(e[ok].mean()), "hit20": float((e[ok] <= 20).mean() * 100), "hit40": float((e[ok] <= 40).mean() * 100)}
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

results["asset_years"] = {
    "M0_tab(M0_clim)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1, all training years)",
    "W_h(M1_harm)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1; ridge 0.1)",
    "wind_clim": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 1; kernel 15 d / 4 h)",
    "BC_tab(M2_v4; analytical chain only)": f"{RECENT_YEARS[0]}-{RECENT_YEARS[-1]} (PASS 2 RECENT_YEARS = TRAIN_YEARS[-1]-4 .. TRAIN_YEARS[-1]; kernel 10 d / 3 h)",
    "W_v6(M3_v6)": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 3; ridge 1e-2)",
    "W_v7C/W_v7D/W_v7raw": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} (PASS 4); lambda selected on val {VAL_YEAR} from {LAMBDA_GRID}",
    "SC_RAW/SC_ANO": "fixed constants 20.0 / 10.0", "EOF/PCA": "not used",
    "train_files_used": train_files_used, "bc_pool_files_used": bc_files_used, "val_files_used": val_files_used,
    "test_files": TEST_FILES}
times = pd.DatetimeIndex(rec["times"])
yy = rec["year"]; dd = np.round(rec["doy"]).astype(int)
day_key = yy * 1000 + dd
uniq = np.unique(day_key)
results["test_window"] = {"n_rows": int(len(months)), "first": str(times[0]), "last": str(times[-1]), "n_days": int(len(uniq))}

# ---- paired error sums / valid counts (same layout as T4_hourly_paired_errors.csv) ----
day_of_row = np.searchsorted(uniq, day_key)
ym_key = np.array([f"{y:04d}-{m:02d}" for y, m in zip(rec["year"], months)])
rows_csv = []
SRC = f"C3_replay_preds_{FOLD}{SUFTAG}fix.npz"
err_cache = {}
def paired_rows(name, p, v):
    a = rec["true"][v]; ok = np.isfinite(a)
    e = circ_err(p, a); ef = e.astype(np.float64) * ok
    rows_csv.append(dict(fold=FOLD, lineage="m0", method=name, var=v, lead_hours=0, group="ALL", key="ALL",
                         err_sum_deg=float(ef.sum()), n_valid=int(ok.sum()), n_issue=int(len(months)), source=SRC))
    for mo in sorted(set(months.tolist())):
        mm = months == mo
        rows_csv.append(dict(fold=FOLD, lineage="m0", method=name, var=v, lead_hours=0, group="MONTH", key=f"{mo:02d}",
                             err_sum_deg=float(ef[mm].sum()), n_valid=int(ok[mm].sum()), n_issue=int(mm.sum()), source=SRC))
    for k in sorted(set(ym_key.tolist())):
        mm = ym_key == k
        rows_csv.append(dict(fold=FOLD, lineage="m0", method=name, var=v, lead_hours=0, group="YEARMONTH", key=k,
                             err_sum_deg=float(ef[mm].sum()), n_valid=int(ok[mm].sum()), n_issue=int(mm.sum()), source=SRC))
    for nm, ml in [("winter_123", [1, 2, 3]), ("transition_45", [4, 5]), ("summer_6", [6])]:
        mm = np.isin(months, ml)
        if mm.sum() == 0:
            continue
        rows_csv.append(dict(fold=FOLD, lineage="m0", method=name, var=v, lead_hours=0, group="SEASON", key=nm,
                             err_sum_deg=float(ef[mm].sum()), n_valid=int(ok[mm].sum()), n_issue=int(mm.sum()), source=SRC))
    dsum = np.bincount(day_of_row, weights=ef.sum(axis=1), minlength=len(uniq))
    dcnt = np.bincount(day_of_row, weights=ok.sum(axis=1).astype(np.float64), minlength=len(uniq))
    dn = np.bincount(day_of_row, minlength=len(uniq))
    for i, d in enumerate(uniq):
        rows_csv.append(dict(fold=FOLD, lineage="m0", method=name, var=v, lead_hours=0, group="DAY", key=int(d),
                             err_sum_deg=float(dsum[i]), n_valid=int(dcnt[i]), n_issue=int(dn[i]), source=SRC))
for v in DIRS:
    for mdl in MODELS:
        paired_rows(mdl, preds[(v, mdl)], v)
    for (vv, mdl), p in preds_orig.items():
        if vv == v:
            paired_rows(mdl + "__archivedlambda", p, v)
cols = ["fold", "lineage", "method", "var", "lead_hours", "group", "key", "err_sum_deg", "n_valid", "n_issue", "source"]
with open(os.path.join(OUT, f"C3_hourly_paired_errors_{FOLD}{SUFTAG}fix.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows_csv:
        w.writerow(r)
log(f"paired-error rows written: {len(rows_csv)}")

# ---- CIs: verbatim daily-block bootstrap (rng 7, 1000) + 7-day paired block (main-table protocol) ----
ci = {}
t_abs = ((times - pd.Timestamp("2001-01-01 00:00")) / pd.Timedelta(hours=1)).values.astype(np.int64)
anchor_fold = int(t_abs[0])
for v in DIRS:
    a = rec["true"][v]; ok_all = np.isfinite(a)
    e6 = circ_err(preds[(v, "M0_clim" if BASE_MODE == "m0" else "M3_v6")], a)
    e7 = circ_err(preds[(v, "M5_v7D")], a)
    rng = np.random.default_rng(7)
    blk_idx = {d: np.where(day_key == d)[0] for d in uniq}
    diffs, m6s, m7s = [], [], []
    for _ in range(1000):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([blk_idx[d] for d in sel])
        ok = ok_all[idx]
        m6s.append(e6[idx][ok].mean()); m7s.append(e7[idx][ok].mean())
        diffs.append(e6[idx][ok].mean() - e7[idx][ok].mean())
    del blk_idx; gc.collect()
    ci[v] = {"v6_mae": [float(np.percentile(m6s, 2.5)), float(np.percentile(m6s, 97.5))],
             "v7D_mae": [float(np.percentile(m7s, 2.5)), float(np.percentile(m7s, 97.5))],
             "gain": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "protocol": "daily blocks, 1000 resamples, default_rng(7) (archived L433-460)"}
    d_flat = (e6 - e7)[ok_all].astype(np.float64)
    idx = np.broadcast_to(t_abs[:, None], ok_all.shape)[ok_all]
    ci[v]["paired_7day_5000_anchor210384"] = paired_block_stats(d_flat, idx, 168, 210384, 5000, 2026110406)
    ci[v]["paired_7day_20000_anchor210384"] = paired_block_stats(d_flat, idx, 168, 210384, 20000, 2026110406)
    ci[v]["paired_7day_5000_anchor_teststart"] = paired_block_stats(d_flat, idx, 168, anchor_fold, 5000, 2026110406)
    ci[v]["paired_7day_20000_anchor_teststart"] = paired_block_stats(d_flat, idx, 168, anchor_fold, 20000, 2026110406)
    ci[v]["paired_7day_5000_anchor0"] = paired_block_stats(d_flat, idx, 168, 0, 5000, 2026110406)
    ci[v]["paired_7day_20000_anchor0"] = paired_block_stats(d_flat, idx, 168, 0, 20000, 2026110406)
    ci[v]["paired_14day_5000_anchor0"] = paired_block_stats(d_flat, idx, 336, 0, 5000, 2026111406)
    log(f"  CI {v}: daily [{ci[v]['gain'][0]:.4f},{ci[v]['gain'][1]:.4f}]  7d(210384) [{ci[v]['paired_7day_5000_anchor210384']['ci95'][0]:.4f},{ci[v]['paired_7day_5000_anchor210384']['ci95'][1]:.4f}]")
    del e6, e7, d_flat, idx; gc.collect()
results["bootstrap_ci"] = ci

# ---- save per-sample predictions, weights and training moments ----
extra = {}
for (v, mdl), p in preds_orig.items():
    extra[f"{v}__{mdl}__archivedlambda"] = p
np.savez_compressed(os.path.join(OUT, f"C3_replay_preds_{FOLD}{SUFTAG}fix.npz"),
                    ocean=ocean, lat=lat_w, lon=lon_w, month=months, year=rec["year"], doy=rec["doy"], hour=rec["hour"],
                    times=np.asarray(times.values),
                    **{f"{v}__{mdl}": preds[(v, mdl)] for v in DIRS for mdl in MODELS},
                    **{f"true__{v}": rec["true"][v] for v in DIRS}, **extra)
mom_out = {}
for nm, mom in [("C", momC), ("D", momD), ("raw", momR)]:
    for part in ["XtX", "s", "c"]:
        for v in DIRS:
            mom_out[f"mom_{nm}_{part}_{v}"] = mom[part][v]
np.savez_compressed(os.path.join(OUT, f"C3_replay_weights_{FOLD}{SUFTAG}fix.npz"),
                    lat=lat_w, lon=lon_w, ocean=ocean, k_dpy=K_DPY, k_dph=K_DPH, n_feat=NFEAT,
                    doy_bins=DOY_BINS, hour_bins=HOUR_BINS, sc_raw=SC_RAW, sc_ano=SC_ANO, lags=np.array(LAGS),
                    lambda_grid=np.array(LAMBDA_GRID),
                    train_years=np.array(TRAIN_YEARS), recent_years=np.array(RECENT_YEARS), val_year=np.array(VAL_YEAR), test_ty=np.array(TY),
                    **{f"W_h_{v}": W_h[v] for v in DIRS}, **{f"M0_s_{v}": M0_tab[v][0] for v in DIRS},
                    **{f"M0_c_{v}": M0_tab[v][1] for v in DIRS},
                    **{f"BC_s_{v}": BC_tab[v][0] for v in DIRS}, **{f"BC_c_{v}": BC_tab[v][1] for v in DIRS},
                    **{f"W_v6_{v}": W_v6[v] for v in DIRS}, wind_clim=wind_clim,
                    **{f"W_v7C_{v}": W_v7["M0"]["C"][v] for v in DIRS}, **{f"W_v7D_{v}": W_v7["M0"]["D"][v] for v in DIRS},
                    **{f"W_v7raw_{v}": W_v7["M0"]["raw"][v] for v in DIRS},
                    **{f"W_v7C_{v}__archivedlambda": W_v7["M3"]["C"][v] for v in DIRS},
                    **{f"W_v7D_{v}__archivedlambda": W_v7["M3"]["D"][v] for v in DIRS},
                    **{f"W_v7raw_{v}__archivedlambda": W_v7["M3"]["raw"][v] for v in DIRS},
                    best_lam=np.array([best_lam["M0"][f"D/{v}"] for v in DIRS]),
                    best_lam_archived_M3base=np.array([best_lam["M3"][f"D/{v}"] for v in DIRS]),
                    **mom_out)
del mom_out; gc.collect()

# ---- reconciliation against the ORIGINAL archived outputs (and the round-1 T4 replay) ----
recon = {"original_json": None, "original_json_sha256": None, "best_lam_M3base_vs_original": None,
         "overall_max_abs_diff": None, "monthly_max_abs_diff": None, "season_max_abs_diff": None,
         "overall_archived_lambda_vs_original": None, "preds_vs_original_npz": None, "weights_vs_original_npz": None,
         "preds_vs_T4_replay": None, "weights_vs_T4_replay": None}
oj = os.path.join(E1, f"e1_full_{FOLD}{SUFTAG}.json")
if os.path.exists(oj):
    J = json.load(open(oj, encoding="utf-8"))
    recon["original_json"] = oj; recon["original_json_sha256"] = sha_file(oj)
    recon["best_lam_M3base_vs_original"] = {k: {"replay_M3base": best_lam["M3"][k], "original": float(J["best_lam"][k]),
                                               "equal": bool(best_lam["M3"][k] == float(J["best_lam"][k]))} for k in best_lam["M3"]}
    recon["best_lam_M0base_vs_original"] = {k: {"replay_M0base": best_lam["M0"][k], "original": float(J["best_lam"][k]),
                                               "equal": bool(best_lam["M0"][k] == float(J["best_lam"][k]))} for k in best_lam["M0"]}
    d_o = max(abs(results["overall"][k]["mae"] - J["overall"][k]["mae"]) for k in J["overall"])
    recon["overall_max_abs_diff"] = {"value": float(d_o), "n_keys": len(J["overall"]),
                                     "per_key": {k: float(results["overall"][k]["mae"] - J["overall"][k]["mae"]) for k in J["overall"]}}
    d_m = max(abs(results["monthly"][mo][k] - J["monthly"][mo][k]) for mo in J["monthly"] for k in J["monthly"][mo])
    recon["monthly_max_abs_diff"] = float(d_m)
    d_s = max(abs(results["season"][s][k] - J["season"][s][k]) for s in J["season"] for k in J["season"][s])
    recon["season_max_abs_diff"] = float(d_s)
    if "bootstrap_ci" in J:
        recon["daily_ci_vs_original"] = {v: {"replay": ci[v]["gain"], "original": J["bootstrap_ci"][v]["gain"]} for v in J["bootstrap_ci"]}
    if "overall_archived_lambda" in results:
        recon["overall_archived_lambda_vs_original"] = {k: float(results["overall_archived_lambda"][k]["mae"] - J["overall"][k]["mae"])
                                                       for k in results["overall_archived_lambda"]}
    recon["table10_cells"] = {v: {"M0_replay": results["overall"][f"{v}/M0_clim"]["mae"], "M0_original": J["overall"][f"{v}/M0_clim"]["mae"],
                                  "M5_replay": results["overall"][f"{v}/M5_v7D"]["mae"], "M5_original": J["overall"][f"{v}/M5_v7D"]["mae"]}
                              for v in DIRS}
    del J
if FOLD == "main":
    op = os.path.join(E1, "e1_preds_main_m0.npz"); ow = os.path.join(E1, "v7_weights_main_m0.npz")
    if os.path.exists(op):
        z = np.load(op); dz = {}
        for v in DIRS:
            a_ok = np.isfinite(z[f"true__{v}"])
            dz[f"true__{v}"] = {"max_abs_diff": float(np.nanmax(np.abs(z[f"true__{v}"][a_ok] - rec["true"][v][a_ok]))) if a_ok.any() else 0.0,
                                "n_valid": int(a_ok.sum())}
            for mdl in MODELS:
                d = np.abs(np.asarray(z[f"{v}__{mdl}"], dtype=np.float32) - preds[(v, mdl)]); d = np.minimum(d, 360 - d)
                dz[f"{v}__{mdl}"] = {"max_circ_diff_deg": float(d.max()), "mean_circ_diff_deg": float(d.mean()),
                                     "n_exact_equal": int((d == 0).sum()), "n_total": int(d.size)}
        recon["preds_vs_original_npz"] = {"path": op, "sha256": sha_file(op), "date": str(pd.Timestamp(os.path.getmtime(op))), "per_array": dz}
        del z
    if os.path.exists(ow):
        z = np.load(ow); dz = {}
        for key in ["W_h_mwd", "W_h_mdww", "W_h_mdts", "W_v6_mwd", "W_v6_mdww", "W_v6_mdts", "wind_clim",
                    "BC_s_mwd", "BC_c_mwd", "BC_s_mdww", "BC_c_mdww", "BC_s_mdts", "BC_c_mdts",
                    "W_v7C_mwd", "W_v7C_mdww", "W_v7C_mdts", "W_v7D_mwd", "W_v7D_mdww", "W_v7D_mdts"]:
            if key in z.files:
                ref = {"W_h_mwd": W_h["mwd"], "W_h_mdww": W_h["mdww"], "W_h_mdts": W_h["mdts"],
                       "W_v6_mwd": W_v6["mwd"], "W_v6_mdww": W_v6["mdww"], "W_v6_mdts": W_v6["mdts"], "wind_clim": wind_clim,
                       "BC_s_mwd": BC_tab["mwd"][0], "BC_c_mwd": BC_tab["mwd"][1], "BC_s_mdww": BC_tab["mdww"][0], "BC_c_mdww": BC_tab["mdww"][1],
                       "BC_s_mdts": BC_tab["mdts"][0], "BC_c_mdts": BC_tab["mdts"][1],
                       "W_v7C_mwd": W_v7["M0"]["C"]["mwd"], "W_v7C_mdww": W_v7["M0"]["C"]["mdww"], "W_v7C_mdts": W_v7["M0"]["C"]["mdts"],
                       "W_v7D_mwd": W_v7["M0"]["D"]["mwd"], "W_v7D_mdww": W_v7["M0"]["D"]["mdww"], "W_v7D_mdts": W_v7["M0"]["D"]["mdts"]}[key]
                dz[key] = {"max_abs_diff": float(np.max(np.abs(np.asarray(z[key], dtype=np.float64) - np.asarray(ref, dtype=np.float64))))}
        dz["best_lam_original"] = np.asarray(z["best_lam"]).tolist() if "best_lam" in z.files else None
        recon["weights_vs_original_npz"] = {"path": ow, "sha256": sha_file(ow), "per_array": dz}
        del z
else:
    rp = os.path.join(T4, f"T4_replay_preds_{FOLD}_m0.npz"); rw = os.path.join(T4, f"T4_replay_weights_{FOLD}_m0.npz")
    if os.path.exists(rp):
        z = np.load(rp); dz = {}
        for v in DIRS:
            for mdl in MODELS:
                if f"{v}__{mdl}" in z.files:
                    d = np.abs(np.asarray(z[f"{v}__{mdl}"], dtype=np.float32) - preds[(v, mdl)]); d = np.minimum(d, 360 - d)
                    dz[f"{v}__{mdl}"] = {"max_circ_diff_deg": float(d.max()), "n_exact_equal": int((d == 0).sum()), "n_total": int(d.size)}
        recon["preds_vs_T4_replay"] = {"path": rp, "sha256": sha_file(rp), "per_array": dz}
        del z
    if os.path.exists(rw):
        z = np.load(rw); dz = {}
        for key in ["W_h_mwd", "W_h_mdww", "W_h_mdts", "W_v6_mwd", "W_v6_mdww", "W_v6_mdts", "wind_clim",
                    "BC_s_mwd", "BC_c_mwd", "BC_s_mdww", "BC_c_mdww", "BC_s_mdts", "BC_c_mdts",
                    "W_v7C_mwd", "W_v7C_mdww", "W_v7C_mdts", "W_v7D_mwd", "W_v7D_mdww", "W_v7D_mdts"]:
            if key in z.files:
                ref = {"W_h_mwd": W_h["mwd"], "W_h_mdww": W_h["mdww"], "W_h_mdts": W_h["mdts"],
                       "W_v6_mwd": W_v6["mwd"], "W_v6_mdww": W_v6["mdww"], "W_v6_mdts": W_v6["mdts"], "wind_clim": wind_clim,
                       "BC_s_mwd": BC_tab["mwd"][0], "BC_c_mwd": BC_tab["mwd"][1], "BC_s_mdww": BC_tab["mdww"][0], "BC_c_mdww": BC_tab["mdww"][1],
                       "BC_s_mdts": BC_tab["mdts"][0], "BC_c_mdts": BC_tab["mdts"][1],
                       "W_v7C_mwd": W_v7["M0"]["C"]["mwd"], "W_v7C_mdww": W_v7["M0"]["C"]["mdww"], "W_v7C_mdts": W_v7["M0"]["C"]["mdts"],
                       "W_v7D_mwd": W_v7["M0"]["D"]["mwd"], "W_v7D_mdww": W_v7["M0"]["D"]["mdww"], "W_v7D_mdts": W_v7["M0"]["D"]["mdts"]}[key]
                dz[key] = {"max_abs_diff": float(np.max(np.abs(np.asarray(z[key], dtype=np.float64) - np.asarray(ref, dtype=np.float64))))}
        recon["weights_vs_T4_replay"] = {"path": rw, "sha256": sha_file(rw), "per_array": dz}
        del z
results["reconciliation"] = recon
results["script"] = {"path": os.path.abspath(__file__), "sha256": sha_file(os.path.abspath(__file__)),
                     "data_dir": DATA, "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                     "numpy": np.__version__, "pandas": pd.__version__, "elapsed_s": time.time() - T0}
with open(os.path.join(OUT, f"C3_replay_{FOLD}{SUFTAG}fix.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print(f"\n[{FOLD}{SUFTAG}fix] overall MAE (corrected M0-base λ selection):")
for v in DIRS:
    print(f"  {v}: " + "  ".join(f"{mdl}={results['overall'][f'{v}/{mdl}']['mae']:.4f}°" for mdl in MODELS))
log(f"reconciliation: overall max|diff| vs original JSON = {recon['overall_max_abs_diff']['value'] if isinstance(recon['overall_max_abs_diff'], dict) else recon['overall_max_abs_diff']}")
log('Complete')
_log.close()
