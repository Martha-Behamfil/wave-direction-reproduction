# -*- coding: utf-8 -*-
'E23 ours full.'






import os, sys, json, gc, time
import numpy as np
import xarray as xr
import pandas as pd

VARIANT = (sys.argv[1] if len(sys.argv) > 1 else "h4").lower()
W = np.load(os.environ.get("PAPER_E23_BASE_WEIGHTS", "./e1_results/v7_weights_main.npz"))
DATA = os.environ.get("ERA5_DATA", "./era5_scs")
OUT = os.environ.get("PAPER_E23_OUT", "./e1_results")
DIRS = ["mwd", "mdww", "mdts"]
LEADS = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720]
LEADS_ALL = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720]
LEADS = LEADS_ALL           
NL = len(LEADS)
DENSE = list(range(1, 25))
SPARSE = [1, 2, 3, 6, 12, 24, 48, 72]
WLAGS = [3, 24, 72]
MAXLAG = 72
TRAIN_YEARS = list(range(2001, 2024))
VAL_YEAR = 2024
TEST_FILES = [(2025, "1-6"), (2025, "7-12"), (2026, "1-6")]
LAMBDAS = [1.0, 5.0, 25.0, 100.0]
if os.environ.get("E23_LAM") == "fine":   
    LAMBDAS = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]

K_DPY, K_DPH = int(W["k_dpy"]), int(W["k_dph"])
NFEAT = int(W["n_feat"])
DOY_BINS, HOUR_BINS = W["doy_bins"], W["hour_bins"]
SC_RAW, SC_ANO = float(W["sc_raw"]), float(W["sc_ano"])
ocean = W["ocean"].astype(bool)
lat_w, lon_w = W["lat"], W["lon"]
jj, ii = np.where(ocean)
n = jj.size
wind_clim = W["wind_clim"]
N_DOY, N_HOUR = DOY_BINS.size, HOUR_BINS.size
if VARIANT == "h4":
    F_H = 21 + 16 + 4 + 16 + 16
elif VARIANT == "h5":
    F_H = 21 + 48 + 32 + 4 + 16 + 16
elif VARIANT == "h6":  
    F_H = 21 + 48 + 32 + 4 + 16 + 16 + 2 + (2 * 24) + 24
elif VARIANT == "h7":  
    F_H = 21 + 48 + 32 + 4 + 16 + 16 + 2 + (2 * 24) + 24 + 32 + 2
elif VARIANT == "h8":  
    F_H = 21 + 48 + 32 + 4 + 16 + 16 + 2 + (2 * 24) + 24 + 32 + 2 + 4 + 4
elif VARIANT == "h9":  
    F_H = 21 + 48 + 32 + 4 + 16 + 16 + 2 + (2 * 24) + 24 + 32 + 2 + 4 + 4 + 18
else:  
    F_H = 21 + 48 + 32 + 4 + 16 + 16 + 2 + (2 * 24) + 24 + 32 + 2 + 4 + 4 + 18 + 32 + 32 + 12
DENSE_SHORT = list(range(1, 13))            # 1-12h
SHORT_ONLY = VARIANT in ("h6", "h7", "h8", "h9", "h10")
SUF = os.environ.get("E23_SUF", "")         
BASE_MODE = os.environ.get("E23_BASE", "m3").lower()   
M0T = np.load(os.path.join(OUT, "m0_table.npz")) if BASE_MODE == "m0" else None
EOF_H10 = np.load(os.path.join(OUT, "eof_basis_h10.npz")) if os.path.exists(os.path.join(OUT, "eof_basis_h10.npz")) else None
SUBSTEP = int(os.environ.get("E23_SUBSTEP", 8 if VARIANT in ("h4", "h5") else 12))
if SHORT_ONLY:
    LEADS = LEADS_ALL[:7]                   # [1,3,6,12,24,48,72]
    NL = len(LEADS)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s][{VARIANT}] {m}", flush=True)



SKIP_TRAIN = os.environ.get("E23_SKIP_TRAIN", "0") == "1"
STOP_AFTER_TRAIN = os.environ.get("E23_STOP_AFTER_TRAIN", "0") == "1"


pt_id = -np.ones(ocean.shape, int); pt_id[jj, ii] = np.arange(n)
NB = np.full((n, 8), -1, int)
for k in range(n):
    a, b = jj[k], ii[k]; c = 0
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if da == 0 and db == 0:
                continue
            aa, bb = a + da, b + db
            if 0 <= aa < ocean.shape[0] and 0 <= bb < ocean.shape[1] and pt_id[aa, bb] >= 0:
                NB[k, c] = pt_id[aa, bb]
            c += 1
NBc = np.clip(NB, 0, n - 1); NBm = (NB >= 0).astype(np.float32)


NB2 = np.full((n, 16), -1, int)
for k in range(n):
    a, b = jj[k], ii[k]; c = 0
    for da in (-2, -1, 0, 1, 2):
        for db in (-2, -1, 0, 1, 2):
            if max(abs(da), abs(db)) != 2:
                continue
            aa, bb = a + da, b + db
            if 0 <= aa < ocean.shape[0] and 0 <= bb < ocean.shape[1] and pt_id[aa, bb] >= 0:
                NB2[k, c] = pt_id[aa, bb]
            c += 1
NB2c = np.clip(NB2, 0, n - 1); NB2m = (NB2 >= 0).astype(np.float32)


NB9 = np.full((n, 81), -1, int)
for k in range(n):
    a, b = jj[k], ii[k]; c = 0
    for da in range(-4, 5):
        for db in range(-4, 5):
            aa, bb = a + da, b + db
            if 0 <= aa < ocean.shape[0] and 0 <= bb < ocean.shape[1] and pt_id[aa, bb] >= 0:
                NB9[k, c] = pt_id[aa, bb]
            c += 1
NB9c = np.clip(NB9, 0, n - 1); NB9m = (NB9 >= 0).astype(np.float32)


_R8 = [(-3, 0), (0, 3), (3, 0), (0, -3), (-3, 3), (3, 3), (3, -3), (-3, -3)]
NB8 = np.full((n, 8), -1, int)
for k in range(n):
    a, b = jj[k], ii[k]; c = 0
    for da, db in _R8:
        aa, bb = a + da, b + db
        if 0 <= aa < ocean.shape[0] and 0 <= bb < ocean.shape[1] and pt_id[aa, bb] >= 0:
            NB8[k, c] = pt_id[aa, bb]
        c += 1
NB8c = np.clip(NB8, 0, n - 1); NB8m = (NB8 >= 0).astype(np.float32)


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

def windclim_at(doy, hour):
    di = np.clip(np.searchsorted(DOY_BINS, doy), 1, N_DOY - 1)
    hi = np.clip(np.searchsorted(HOUR_BINS, hour), 1, N_HOUR - 1)
    fd = np.clip((doy - DOY_BINS[di - 1]) / np.maximum(DOY_BINS[di] - DOY_BINS[di - 1], 1e-6), 0, 1)
    fh = np.clip((hour - HOUR_BINS[hi - 1]) / np.maximum(HOUR_BINS[hi] - HOUR_BINS[hi - 1], 1e-6), 0, 1)
    w00 = ((1 - fd) * (1 - fh))[:, None, None]; w01 = ((1 - fd) * fh)[:, None, None]
    w10 = (fd * (1 - fh))[:, None, None]; w11 = (fd * fh)[:, None, None]
    return (w00 * wind_clim[di - 1, hi - 1] + w01 * wind_clim[di - 1, hi]
            + w10 * wind_clim[di, hi - 1] + w11 * wind_clim[di, hi]).astype(np.float32)

def base_full(doy, hour, v):
    
    
    if BASE_MODE == "m0":
        s = bilin(doy, hour, M0T[f"m0_s_{v}"].astype(np.float32))
        c = bilin(doy, hour, M0T[f"m0_c_{v}"].astype(np.float32))
        return np.stack([s, c], axis=-1).astype(np.float32)
    X = build_X(doy, hour)
    s = X @ W[f"W_h_{v}"][:, :, 0]; c = X @ W[f"W_h_{v}"][:, :, 1]
    a0 = np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)
    rs = bilin(doy, hour, W[f"BC_s_{v}"].astype(np.float32))
    rc = bilin(doy, hour, W[f"BC_c_{v}"].astype(np.float32))
    nn_ = np.sqrt(rs ** 2 + rc ** 2 + 1e-12); rs = rs / nn_; rc = rc / nn_
    r0 = np.deg2rad(a0)
    s1 = np.sin(r0) * rc + np.cos(r0) * rs
    c1 = np.cos(r0) * rc - np.sin(r0) * rs
    uv = windclim_at(doy, hour)
    un = uv[:, :, 0] / SC_RAW; vn = uv[:, :, 1] / SC_RAW
    Ff = np.stack([un, vn, un ** 2, vn ** 2, un * vn, np.ones_like(un)], axis=-1).astype(np.float32)
    R = np.einsum('tnf,nfq->tnq', Ff, W[f"W_v6_{v}"])
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    return np.stack([s1 * (R[:, :, 1] / nr) + c1 * (R[:, :, 0] / nr),
                     c1 * (R[:, :, 1] / nr) - s1 * (R[:, :, 0] / nr)], axis=-1).astype(np.float32)


def year_files(years):
    out = []
    for y in years:
        for h in ["1-6", "7-12"]:
            fw = os.path.join(DATA, "WAVES", f"{y}_{h}_waves.nc")
            fu = os.path.join(DATA, "WIND", f"{y}_{h}_wind.nc")
            if os.path.exists(fw):
                out.append((y, h, fw, fu))
    return out

def load_pair(fw, fu):
    ds = xr.open_dataset(fw)
    t = pd.DatetimeIndex(ds["time"].values)
    rec = {"doy": t.dayofyear.values.astype(float), "hour": t.hour.values.astype(float),
           "true": {v: ds[v].values[:, jj, ii].astype(np.float32) for v in DIRS}}
    ds.close()
    du = xr.open_dataset(fu)
    tk = "valid_time" if "valid_time" in du.dims else "time"
    tu = pd.DatetimeIndex(du[tk].values)
    _, isel, iu = np.intersect1d(t.values, tu.values, return_indices=True)
    lat_u, lon_u = du["latitude"].values, du["longitude"].values
    lai = np.array([np.argmin(np.abs(lat_u - t2)) for t2 in lat_w])
    loi = np.array([np.argmin(np.abs(lon_u - t2)) for t2 in lon_w])
    rec["u"] = du["u10"].values.astype(np.float32)[iu][:, lai][:, :, loi][:, ocean]
    rec["v"] = du["v10"].values.astype(np.float32)[iu][:, lai][:, :, loi][:, ocean]
    rec["doy"] = rec["doy"][isel]; rec["hour"] = rec["hour"][isel]
    for vv in DIRS:
        rec["true"][vv] = rec["true"][vv][isel]
    du.close()
    return rec

def roll_mean(x, w):
    cc = np.cumsum(np.concatenate([np.full((1,) + x.shape[1:], x[0]), x], axis=0), axis=0)
    o = (cc[w:] - cc[:-w]) / w
    return np.concatenate([np.full((w - 1,) + x.shape[1:], o[0]), o], axis=0)

def sc_of(rec, vk):
    a = rec["true"][DIRS[vk]]
    rad = np.deg2rad(np.where(np.isfinite(a), a, 0.0))
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)

def build_feats(rec, vk):
    T = len(rec["doy"])
    uv = windclim_at(rec["doy"], rec["hour"])
    up = ((rec["u"] - uv[:, :, 0]) / SC_ANO).astype(np.float32)
    vp = ((rec["v"] - uv[:, :, 1]) / SC_ANO).astype(np.float32)
    f = [np.stack([up, vp, up ** 2, vp ** 2, up * vp, np.ones_like(up)], axis=-1)]
    wl = {0: (up, vp)}
    for L in WLAGS:
        uL = np.roll(up, L, 0); uL[:L] = up[0]
        vL = np.roll(vp, L, 0); vL[:L] = vp[0]
        f.append(np.stack([uL, vL, uL ** 2, vL ** 2, uL * vL], axis=-1))
        wl[L] = (uL, vL)
    s, c = sc_of(rec, vk)
    lags = DENSE if VARIANT in ("h5", "h6", "h7", "h8", "h9", "h10") else SPARSE
    for L in lags:
        sL = np.roll(s, L, 0); sL[:L] = s[0]
        cL = np.roll(c, L, 0); cL[:L] = c[0]
        f.append(sL[..., None]); f.append(cL[..., None])
    f.append(roll_mean(s, 24)[..., None]); f.append(roll_mean(c, 24)[..., None])
    f.append(roll_mean(s, 72)[..., None]); f.append(roll_mean(c, 72)[..., None])
    if VARIANT in ("h5", "h6", "h7", "h8", "h9", "h10"):
        for j, v2 in enumerate(DIRS):
            if j == vk:
                continue
            s2, c2 = sc_of(rec, j)
            for L in SPARSE:
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
    if VARIANT in ("h6", "h7", "h8", "h9", "h10"):
        
        f.append(s[..., None]); f.append(c[..., None])
        
        for j, v2 in enumerate(DIRS):
            if j == vk:
                continue
            s2, c2 = sc_of(rec, j)
            for L in DENSE_SHORT:
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
        for L in DENSE_SHORT:
            uL = np.roll(up, L, 0); uL[:L] = up[0]
            vL = np.roll(vp, L, 0); vL[:L] = vp[0]
            f.append(uL[..., None]); f.append(vL[..., None])
    se = np.concatenate([s, np.zeros((T, 1), np.float32)], axis=1)[:, NBc] * NBm[None]
    ce = np.concatenate([c, np.zeros((T, 1), np.float32)], axis=1)[:, NBc] * NBm[None]
    f.append(se); f.append(ce)
    ue = np.concatenate([up, np.zeros((T, 1), np.float32)], axis=1)[:, NBc] * NBm[None]
    ve = np.concatenate([vp, np.zeros((T, 1), np.float32)], axis=1)[:, NBc] * NBm[None]
    f.append(ue); f.append(ve)
    if VARIANT == "h7":
        
        s2e = np.concatenate([s, np.zeros((T, 1), np.float32)], axis=1)[:, NB2c] * NB2m[None]
        c2e = np.concatenate([c, np.zeros((T, 1), np.float32)], axis=1)[:, NB2c] * NB2m[None]
        f.append(s2e); f.append(c2e)
        cnt = 1.0 + NBm.sum(axis=1) + NB2m.sum(axis=1)                 # (n,)
        s_tot = s + (se * NBm).sum(axis=2) + (s2e * NB2m).sum(axis=2)
        c_tot = c + (ce * NBm).sum(axis=2) + (c2e * NB2m).sum(axis=2)
        f.append((s_tot / cnt[None, :])[..., None])
        f.append((c_tot / cnt[None, :])[..., None])
    if VARIANT in ("h8", "h9", "h10"):
        
        s2e = np.concatenate([s, np.zeros((T, 1), np.float32)], axis=1)[:, NB2c] * NB2m[None]
        c2e = np.concatenate([c, np.zeros((T, 1), np.float32)], axis=1)[:, NB2c] * NB2m[None]
        f.append(s2e); f.append(c2e)
        cnt5 = 1.0 + NBm.sum(axis=1) + NB2m.sum(axis=1)
        f.append(((s + (se * NBm).sum(axis=2) + (s2e * NB2m).sum(axis=2)) / cnt5[None, :])[..., None])
        f.append(((c + (ce * NBm).sum(axis=2) + (c2e * NB2m).sum(axis=2)) / cnt5[None, :])[..., None])
        cnt9 = np.maximum(NB9m.sum(axis=1), 1.0)
        s9e = np.concatenate([s, np.zeros((T, 1), np.float32)], axis=1)[:, NB9c] * NB9m[None]
        c9e = np.concatenate([c, np.zeros((T, 1), np.float32)], axis=1)[:, NB9c] * NB9m[None]
        u9e = np.concatenate([up, np.zeros((T, 1), np.float32)], axis=1)[:, NB9c] * NB9m[None]
        v9e = np.concatenate([vp, np.zeros((T, 1), np.float32)], axis=1)[:, NB9c] * NB9m[None]
        f.append((s9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((c9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((u9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((v9e.sum(axis=2) / cnt9[None, :])[..., None])
        
        f.append(np.repeat(s.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(c.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(up.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(vp.mean(axis=1, keepdims=True), n, axis=1)[..., None])
    if VARIANT in ("h9", "h10"):
        
        for L in [0] + list(WLAGS):
            uu, vv = wl[L]
            f.append((s * uu)[..., None]); f.append((s * vv)[..., None])
            f.append((c * uu)[..., None]); f.append((c * vv)[..., None])
        
        mag = np.sqrt(up ** 2 + vp ** 2)
        f.append((s * mag)[..., None]); f.append((c * mag)[..., None])
    if VARIANT == "h10":
        if EOF_H10 is None:
            raise SystemExit('h10 requires e1_results/eof_basis_h10.npz')
        if BASE_MODE != "m0":
            raise SystemExit('h10 mode anomalies are referenced to M0. Set E23_BASE=m0.')
        
        base_ang = {}
        for j, v2 in enumerate(DIRS):
            bfj = base_full(rec["doy"], rec["hour"], v2)
            base_ang[j] = np.arctan2(bfj[:, :, 0], bfj[:, :, 1])
        anom = {"w_u": up, "w_v": vp}
        for j, v2 in enumerate(DIRS):
            s2, c2 = sc_of(rec, j)
            th2 = np.arctan2(s2, c2)
            d2 = np.arctan2(np.sin(th2 - base_ang[j]), np.cos(th2 - base_ang[j]))
            anom[f"{v2}_s"] = np.sin(d2).astype(np.float32)
            anom[f"{v2}_c"] = np.cos(d2).astype(np.float32)
        for key, X in anom.items():
            phi = EOF_H10[f"eof_{key}"]                    # (n, K)
            mu = EOF_H10[f"mu_{key}"]                      # (n,)
            coef = (X - mu[None, :]) @ phi                 # (T, K)
            for k in range(coef.shape[1]):
                f.append(np.repeat(coef[:, k][:, None], n, axis=1)[..., None])
        
        se8 = np.concatenate([s, np.zeros((T, 1), np.float32)], axis=1)[:, NB8c] * NB8m[None]
        ce8 = np.concatenate([c, np.zeros((T, 1), np.float32)], axis=1)[:, NB8c] * NB8m[None]
        ue8 = np.concatenate([up, np.zeros((T, 1), np.float32)], axis=1)[:, NB8c] * NB8m[None]
        ve8 = np.concatenate([vp, np.zeros((T, 1), np.float32)], axis=1)[:, NB8c] * NB8m[None]
        f.append(se8); f.append(ce8); f.append(ue8); f.append(ve8)
        
        for j, v2 in enumerate(DIRS):
            if j == vk:
                continue
            s2, c2 = sc_of(rec, j)
            for L in (96, 120, 168):
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
    return np.concatenate(f, axis=-1).astype(np.float32)

def circ(p, a):
    d = np.abs(p - a) % 360
    return np.where(d <= 180, d, 360 - d)

def pred_sc(F, Wt):
    'Pred sc.'
    T_, n_, f_ = F.shape
    out = np.empty((T_, n_, 2), np.float32)
    CH = 1500
    for t0 in range(0, T_, CH):
        t1 = min(t0 + CH, T_)
        out[t0:t1] = np.matmul(F[t0:t1].transpose(1, 0, 2), Wt).transpose(1, 0, 2)
    return np.mod(np.rad2deg(np.arctan2(out[:, :, 0], out[:, :, 1])), 360.0).astype(np.float32)

def apply_rot(base_deg, F, Wt):
    T_, n_, f_ = F.shape
    R = np.empty((T_, n_, 2), np.float32)
    CH = 1500
    for t0 in range(0, T_, CH):
        t1 = min(t0 + CH, T_)
        R[t0:t1] = np.matmul(F[t0:t1].transpose(1, 0, 2), Wt).transpose(1, 0, 2)
    nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
    rs = R[:, :, 0] / nr; rc = R[:, :, 1] / nr
    b = np.deg2rad(base_deg)
    return np.mod(np.rad2deg(np.arctan2(np.sin(b) * rc + np.cos(b) * rs,
                                        np.cos(b) * rc - np.sin(b) * rs)), 360.0).astype(np.float32)

def solve(XtX_l, Xty_l, lam):
    'Solve.'
    A = XtX_l + (lam * np.eye(XtX_l.shape[1], dtype=np.float32))[None]
    try:
        return np.linalg.solve(A, Xty_l)
    except np.linalg.LinAlgError:
        Ww = np.zeros((XtX_l.shape[0], XtX_l.shape[1], 2), np.float32)
        Ww[:, 0, 1] = 1.0
        return Ww

def accum_both(XtXv, Xtyv, li, F, aL, ok, bf):
    sw = np.sqrt(ok.astype(np.float32)); Fw_ = F * sw[..., None]
    rad = np.deg2rad(np.where(ok, aL, 0.0))
    bb = np.arctan2(bf[:, :, 0], bf[:, :, 1])
    dth = np.arctan2(np.sin(rad - bb), np.cos(rad - bb))
    for d, tgt in (("A", rad), ("B", dth)):
        
        XtXv[d][li] += np.einsum('tnf,tng->nfg', Fw_, Fw_, optimize=True)
        Xtyv[d][li, :, :, 0] += np.einsum('tnf,tn->nf', Fw_, np.sin(tgt) * sw)
        Xtyv[d][li, :, :, 1] += np.einsum('tnf,tn->nf', Fw_, np.cos(tgt) * sw)


CKPT = os.path.join(OUT, f"e23_moments_{VARIANT}{SUF}.npz")
log(f"Training (2001-2023) features {F_H} two designs" + (' [Loading the existing checkpoint]' if os.path.exists(CKPT) else ""))
XtX = {v: {d: np.zeros((NL, n, F_H, F_H)) for d in "AB"} for v in DIRS}
Xty = {v: {d: np.zeros((NL, n, F_H, 2)) for d in "AB"} for v in DIRS}
_loaded = False
if os.path.exists(CKPT):
    _z = np.load(CKPT)
    for v in DIRS:
        for d in "AB":
            XtX[v][d][:] = _z[f"XtX_{v}_{d}"]; Xty[v][d][:] = _z[f"Xty_{v}_{d}"]
    del _z; _loaded = True
    log('  Checkpoint loaded')
if SKIP_TRAIN and not _loaded:
    raise SystemExit(f"E23_SKIP_TRAIN=1 but the checkpoint {CKPT} does not exist")
for y, h, fw, fu in ([] if (_loaded or SKIP_TRAIN) else year_files(TRAIN_YEARS)):
    rec = load_pair(fw, fu)
    T = len(rec["doy"]); tmax = T - 720
    if tmax <= MAXLAG:
        del rec; continue
    idx = np.arange(MAXLAG, tmax)[::SUBSTEP]   
    for vk, v in enumerate(DIRS):
        Fb = build_feats(rec, vk)[:tmax][idx]
        for li, L in enumerate(LEADS):
            aL = rec["true"][v][idx + L]; ok = np.isfinite(aL)
            bf = base_full(rec["doy"][idx + L], rec["hour"][idx + L], v)
            accum_both(XtX[v], Xty[v], li, Fb, aL, ok, bf)
    del rec, Fb; gc.collect()
    log(f"  {y}-{h}")
if not _loaded:
    
    np.savez(CKPT, **{f"XtX_{v}_{d}": XtX[v][d] for v in DIRS for d in "AB"},
             **{f"Xty_{v}_{d}": Xty[v][d] for v in DIRS for d in "AB"})
    log('  Saved training moments')
if STOP_AFTER_TRAIN:
    log('  Training finished (E23_STOP_AFTER_TRAIN=1)')
    raise SystemExit(0)


log('Selection of λ and design on 2024 validation')
best = {v: [("A", 1.0)] * NL for v in DIRS}
for y, h, fw, fu in year_files([VAL_YEAR]):
    rec = load_pair(fw, fu)
    T = len(rec["doy"]); tmax = T - 720
    idx = np.arange(MAXLAG, tmax)
    for vk, v in enumerate(DIRS):
        Fb = build_feats(rec, vk)[:tmax][idx]
        for li, L in enumerate(LEADS):
            aL = rec["true"][v][idx + L]; ok = np.isfinite(aL)
            bf = base_full(rec["doy"][idx + L], rec["hour"][idx + L], v)
            bb = np.mod(np.rad2deg(np.arctan2(bf[:, :, 0], bf[:, :, 1])), 360.0)
            sc = {}
            for d in "AB":
                for lam in LAMBDAS:
                    Wt = solve(XtX[v][d][li], Xty[v][d][li], lam)
                    pr = pred_sc(Fb, Wt) if d == "A" else apply_rot(bb, Fb, Wt)
                    sc[(d, lam)] = float(circ(pr, aL)[ok].mean())
            best[v][li] = min(sc, key=sc.get)
    del rec, Fb; gc.collect()
for v in DIRS:
    log(f"  {v}: " + " ".join(f"L{LEADS[i]}:{best[v][i][0]}/λ{best[v][i][1]:g}" for i in range(NL)))
WH = {v: [(best[v][li][0], solve(XtX[v][best[v][li][0]][li], Xty[v][best[v][li][0]][li], best[v][li][1]))
          for li in range(NL)] for v in DIRS}
del XtX, Xty; gc.collect()


log('Save validation and test predictions with absolute time indices')
import xarray as _xr

def _file_offsets():
    'File offsets.'
    off = {}; acc = 0
    for y in range(2001, 2027):
        for h in (["1-6", "7-12"] if y < 2026 else ["1-6"]):
            fw = os.path.join(DATA, "WAVES", f"{y}_{h}_waves.nc")
            fu = os.path.join(DATA, "WIND", f"{y}_{h}_wind.nc")
            if not os.path.exists(fw):
                continue
            ds = _xr.open_dataset(fw); du = _xr.open_dataset(fu)
            tw = pd.DatetimeIndex(ds["time"].values)
            tk = "valid_time" if "valid_time" in du.dims else "time"
            tu = pd.DatetimeIndex(du[tk].values)
            cnt = len(np.intersect1d(tw.values, tu.values))
            ds.close(); du.close()
            off[(y, h)] = acc; acc += cnt
    return off

OFFS = _file_offsets()
val_store = {}

def _dump(rec, tag, off):
    'Dump.'
    T = len(rec["doy"]); tmax = T - 720
    idx = np.arange(MAXLAG, tmax)
    val_store[f"{tag}/abs"] = (off + idx).astype(np.int32)
    val_store[f"{tag}/doy"] = rec["doy"][idx].astype(np.float32)
    val_store[f"{tag}/hour"] = rec["hour"][idx].astype(np.float32)
    for vk, v in enumerate(DIRS):
        Fb = build_feats(rec, vk)[:tmax][idx]
        for li, L in enumerate(LEADS):
            d, Wt = WH[v][li]
            if d == "A":
                pr = pred_sc(Fb, Wt)
            else:
                bf = base_full(rec["doy"][idx + L], rec["hour"][idx + L], v)
                bb = np.mod(np.rad2deg(np.arctan2(bf[:, :, 0], bf[:, :, 1])), 360.0)
                pr = apply_rot(bb, Fb, Wt)
            val_store[f"{tag}/{v}/L{L}"] = pr.astype(np.float16)
            val_store[f"{tag}/{v}/L{L}/true"] = rec["true"][v][idx + L].astype(np.float16)

for y, h, fw, fu in year_files([VAL_YEAR]):
    rec = load_pair(fw, fu)
    _dump(rec, "val", OFFS[(y, h)])
    del rec; gc.collect()





PAD = MAXLAG
def _pad_rec(prev, cur, npad=PAD):
    out = {"doy": np.concatenate([prev["doy"][-npad:], cur["doy"]]),
           "hour": np.concatenate([prev["hour"][-npad:], cur["hour"]]),
           "u": np.concatenate([prev["u"][-npad:], cur["u"]]),
           "v": np.concatenate([prev["v"][-npad:], cur["v"]])}
    out["true"] = {v: np.concatenate([prev["true"][v][-npad:], cur["true"][v]]) for v in DIRS}
    return out

def _load_test():
    recs = [load_pair(os.path.join(DATA, "WAVES", f"{yy}_{hh}_waves.nc"),
                      os.path.join(DATA, "WIND", f"{yy}_{hh}_wind.nc")) for (yy, hh) in TEST_FILES]
    G = {"lo": OFFS[TEST_FILES[0]]}
    G["doy"] = np.concatenate([r["doy"] for r in recs])
    G["hour"] = np.concatenate([r["hour"] for r in recs])
    G["true"] = {v: np.concatenate([r["true"][v] for r in recs]) for v in DIRS}
    G["T"] = len(G["doy"])
    return recs, G

log('Test evaluation on common samples from January 2025 to June 2026')
recs, G = _load_test()


lim = G["T"] - 720 - 1
res = {}
for k, r in enumerate(recs):
    prec = _pad_rec(recs[k - 1], r) if k > 0 else r
    n0 = PAD if k > 0 else 0
    j = np.arange(max(n0, PAD), len(prec["doy"]))
    g = OFFS[TEST_FILES[k]] - G["lo"] + (j - n0)      
    keep = g <= lim
    j, g = j[keep], g[keep]
    tag = f"test{TEST_FILES[k][0]}{TEST_FILES[k][1]}"
    val_store[f"{tag}/abs"] = (G["lo"] + g).astype(np.int32)
    val_store[f"{tag}/doy"] = G["doy"][g].astype(np.float32)
    val_store[f"{tag}/hour"] = G["hour"][g].astype(np.float32)
    for vk, v in enumerate(DIRS):
        Fb = build_feats(prec, vk)[j]
        for li, L in enumerate(LEADS):
            tt = g + L
            aL = G["true"][v][tt]; ok = np.isfinite(aL)
            d, Wt = WH[v][li]
            if d == "A":
                pr = pred_sc(Fb, Wt)
            else:
                bf = base_full(G["doy"][tt], G["hour"][tt], v)
                bb = np.mod(np.rad2deg(np.arctan2(bf[:, :, 0], bf[:, :, 1])), 360.0)
                pr = apply_rot(bb, Fb, Wt)
            val_store[f"{tag}/{v}/L{L}"] = pr.astype(np.float16)
            val_store[f"{tag}/{v}/L{L}/true"] = aL.astype(np.float16)
            e = circ(pr, aL)
            res.setdefault((v, L), [0.0, 0])[0] += float(e[ok].sum())
            res[(v, L)][1] += int(ok.sum())
    del Fb, prec; gc.collect()
    log(f"  {TEST_FILES[k][0]}-{TEST_FILES[k][1]} issue time {g.size} status: {int(g[0])}~{int(g[-1])})")
del recs, G
np.savez_compressed(os.path.join(OUT, f"e23_preds_{VARIANT}{SUF}.npz"), **val_store)
log(f"Sample predictions and absolute time indices saved to e23_preds_{VARIANT}{SUF}.npz")

out = {f"{v}/L{L}": res[(v, L)][0] / max(res[(v, L)][1], 1) for v in DIRS for L in LEADS}
json.dump({"variant": VARIANT,
           "design_lambda": {v: [[d, lam] for (d, lam) in best[v]] for v in DIRS},
           "sample": "global [te_lo+72, te_hi-720]",
           "res": out},
          open(os.path.join(OUT, f"e23_{VARIANT}{SUF}.json"), "w", encoding="utf-8"), indent=1)
print(f"\n{ VARIANT.upper() }{SUF} (2025-01~2026-06, common samples):")
for v in DIRS:
    print(f"  {v}: " + "  ".join(f"L{L}={out[f'{v}/L{L}']:.2f}" for L in LEADS))
log(f"Complete → e23_{VARIANT}{SUF}.json")
