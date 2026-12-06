import numpy as np

def make_h9_h10_builder(meta, m0, eof, variant="h10"):
    """Return the frozen historical-feature builder; fitted assets are supplied by the caller.

    The callable accepts rec with doy/hour, u/v and a true dict keyed by mwd,
    mdww and mdts. Here true contains recorded histories ending at the issue
    time, never forecast targets. Use at least 169 contiguous hours when
    evaluating the final row of an h10 history window.
    """
    if variant not in ("h9", "h10"):
        raise ValueError("Expected h9 or h10")
    VARIANT = variant
    BASE_MODE = "m0"
    DIRS = ("mwd", "mdww", "mdts")
    DENSE = list(range(1, 25))
    SPARSE = [1, 2, 3, 6, 12, 24, 48, 72]
    WLAGS = [3, 24, 72]
    DENSE_SHORT = list(range(1, 13))
    ocean = np.asarray(meta["ocean"], dtype=bool)
    jj, ii = np.where(ocean)
    n = jj.size
    DOY_BINS, HOUR_BINS = meta["doy_bins"], meta["hour_bins"]
    N_DOY, N_HOUR = DOY_BINS.size, HOUR_BINS.size
    SC_ANO = float(meta["sc_ano"])
    wind_clim = meta["wind_clim"]
    M0T, EOF_H10 = m0, eof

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
        s = bilin(doy, hour, M0T[f"m0_s_{v}"].astype(np.float32))
        c = bilin(doy, hour, M0T[f"m0_c_{v}"].astype(np.float32))
        return np.stack([s, c], axis=-1).astype(np.float32)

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

    return build_feats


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
