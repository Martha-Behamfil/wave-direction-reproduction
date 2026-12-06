# Extracted from the study authors' wave-direction research implementation.
"""Feature-only dependency for the paper's training and evaluation entry points."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

_DEFAULT_MODEL_DIR = str(Path(__file__).resolve().parents[2] / "model_assets" / "scs_feature_source" / "models")
_DEFAULT_DATA_DIR = os.environ.get("ERA5_DATA", "./era5_scs")

STANDARD_LEADS = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720, 4320]
CTX = 168          
MAXLAG = 72        
WLAGS = [3, 24, 72]
DENSE = list(range(1, 25))
DENSE_SHORT = list(range(1, 13))
SPARSE = [1, 2, 3, 6, 12, 24, 48, 72]
LONG_LAGS = (96, 120, 168)
VARIANT_DIM = {"h5": 137, "h9": 271, "h10": 347}


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


class Predictor:
    def __init__(self, model_dir=None, data_dir=None, verbose=False):
        self.model_dir = model_dir or _DEFAULT_MODEL_DIR
        self.data_dir = data_dir or _DEFAULT_DATA_DIR
        self.verbose = verbose
        self._load_bundle()
        self._build_neighbors()

    def _load_bundle(self):
        md = self.model_dir
        G = np.load(os.path.join(md, "grid_meta.npz"))
        self.lat, self.lon = G["lat"], G["lon"]
        self.ocean = G["ocean"].astype(bool)
        self.jj, self.ii = np.where(self.ocean)
        self.n = self.jj.size
        self.doy_bins, self.hour_bins = G["doy_bins"], G["hour_bins"]
        self.N_DOY, self.N_HOUR = self.doy_bins.size, self.hour_bins.size
        self.sc_ano = float(G["sc_ano"])
        self.wind_clim = G["wind_clim"]
        self.M0 = np.load(os.path.join(md, "m0_table.npz"))
        self.EOF = np.load(os.path.join(md, "eof_basis_h10.npz"))
        
        self.latn = ((self.lat[self.jj] - 10.0) / 10.0).astype(np.float32)
        self.lonn = ((self.lon[self.ii] - 100.0) / 20.0).astype(np.float32)
        
        self._lat_sorted = np.sort(self.lat)
        self._lat_rev = np.argsort(self.lat)

    def _build_neighbors(self):
        'Build neighbors.'
        ocean = self.ocean
        pt_id = -np.ones(ocean.shape, int)
        pt_id[self.jj, self.ii] = np.arange(self.n)

        def collect(offsets, width):
            tab = np.full((self.n, width), -1, int)
            for k in range(self.n):
                a, b = self.jj[k], self.ii[k]
                c = 0
                for da, db in offsets:
                    aa, bb = a + da, b + db
                    if 0 <= aa < ocean.shape[0] and 0 <= bb < ocean.shape[1] and pt_id[aa, bb] >= 0:
                        tab[k, c] = pt_id[aa, bb]
                    c += 1
            return tab

        self.NB = collect([(da, db) for da in (-1, 0, 1) for db in (-1, 0, 1)
                           if (da, db) != (0, 0)], 8)
        self.NB2 = collect([(da, db) for da in (-2, -1, 0, 1, 2) for db in (-2, -1, 0, 1, 2)
                            if max(abs(da), abs(db)) == 2], 16)
        self.NB9 = collect([(da, db) for da in range(-4, 5) for db in range(-4, 5)], 81)
        self.NB8 = collect([(-3, 0), (0, 3), (3, 0), (0, -3), (-3, 3), (3, 3), (3, -3), (-3, -3)], 8)
        for nm in ("NB", "NB2", "NB9", "NB8"):
            tab = getattr(self, nm)
            setattr(self, nm + "c", np.clip(tab, 0, self.n - 1))
            setattr(self, nm + "m", (tab >= 0).astype(np.float32))

    def bilin(self, doy, hour, arr):
        di = np.clip(np.searchsorted(self.doy_bins, doy), 1, self.N_DOY - 1)
        hi = np.clip(np.searchsorted(self.hour_bins, hour), 1, self.N_HOUR - 1)
        fd = np.clip((doy - self.doy_bins[di - 1]) /
                     np.maximum(self.doy_bins[di] - self.doy_bins[di - 1], 1e-6), 0, 1)
        fh = np.clip((hour - self.hour_bins[hi - 1]) /
                     np.maximum(self.hour_bins[hi] - self.hour_bins[hi - 1], 1e-6), 0, 1)
        w00 = ((1 - fd) * (1 - fh))[:, None]
        w01 = ((1 - fd) * fh)[:, None]
        w10 = (fd * (1 - fh))[:, None]
        w11 = (fd * fh)[:, None]
        return (w00 * arr[di - 1, hi - 1] + w01 * arr[di - 1, hi]
                + w10 * arr[di, hi - 1] + w11 * arr[di, hi])

    def windclim_at(self, doy, hour):
        di = np.clip(np.searchsorted(self.doy_bins, doy), 1, self.N_DOY - 1)
        hi = np.clip(np.searchsorted(self.hour_bins, hour), 1, self.N_HOUR - 1)
        fd = np.clip((doy - self.doy_bins[di - 1]) /
                     np.maximum(self.doy_bins[di] - self.doy_bins[di - 1], 1e-6), 0, 1)
        fh = np.clip((hour - self.hour_bins[hi - 1]) /
                     np.maximum(self.hour_bins[hi] - self.hour_bins[hi - 1], 1e-6), 0, 1)
        w00 = ((1 - fd) * (1 - fh))[:, None, None]
        w01 = ((1 - fd) * fh)[:, None, None]
        w10 = (fd * (1 - fh))[:, None, None]
        w11 = (fd * fh)[:, None, None]
        wc = self.wind_clim
        return (w00 * wc[di - 1, hi - 1] + w01 * wc[di - 1, hi]
                + w10 * wc[di, hi - 1] + w11 * wc[di, hi]).astype(np.float32)

    def m0_sc(self, doy, hour, v="mwd"):
        s = self.bilin(doy, hour, self.M0[f"m0_s_{v}"].astype(np.float32))
        c = self.bilin(doy, hour, self.M0[f"m0_c_{v}"].astype(np.float32))
        return s, c

    def m0_deg(self, doy, hour, v="mwd"):
        s, c = self.m0_sc(doy, hour, v)
        return np.mod(np.rad2deg(np.arctan2(s, c)), 360.0).astype(np.float32)

    def _half_of(self, dt):
        return "1-6" if dt.month <= 6 else "7-12"

    def _load_pair(self, year, half):
        fw = os.path.join(self.data_dir, "WAVES", f"{year}_{half}_waves.nc")
        fu = os.path.join(self.data_dir, "WIND", f"{year}_{half}_wind.nc")
        if not (os.path.exists(fw) and os.path.exists(fu)):
            return None
        ds = xr.open_dataset(fw)
        du = xr.open_dataset(fu)
        t = pd.DatetimeIndex(ds["time"].values)
        tk = "valid_time" if "valid_time" in du.dims else "time"
        tu = pd.DatetimeIndex(du[tk].values)
        _, isel, iu = np.intersect1d(t.values, tu.values, return_indices=True)
        lai = np.array([np.argmin(np.abs(du["latitude"].values - a)) for a in self.lat])
        loi = np.array([np.argmin(np.abs(du["longitude"].values - b)) for b in self.lon])
        uk = "u10" if "u10" in du.data_vars else "u"
        vk = "v10" if "v10" in du.data_vars else "v"
        rec = {"time": t[isel],
               "doy": t.dayofyear.values.astype(float)[isel],
               "hour": t.hour.values.astype(float)[isel],
               "u": du[uk].values.astype(np.float32)[iu][:, lai][:, :, loi][:, self.ocean],
               "v": du[vk].values.astype(np.float32)[iu][:, lai][:, :, loi][:, self.ocean],
               "true": {v: ds[v].values.astype(np.float32)[isel][:, self.jj, self.ii]
                        for v in ("mwd", "mdww", "mdts")}}
        ds.close()
        du.close()
        return rec

    def _prev_half(self, year, half):
        if half == "1-6":
            return year - 1, "7-12"
        return year, "1-6"

    def _window(self, t0):
        'Window.'
        t0 = pd.Timestamp(t0).round("h")
        y, h = t0.year, self._half_of(t0)
        rec = self._load_pair(y, h)
        if rec is None:
            return None, f"Data file missing: {y}_{h}"
        t = rec["time"]
        if t0 not in t:
            return None, f"issue time {t0} outside the input data range"
        i0 = int(t.get_loc(t0))
        lo = i0
        
        while lo > 0 and (t[i0] - t[lo - 1]) == pd.Timedelta(hours=i0 - lo + 1):
            lo -= 1
        if i0 - lo + 1 < MAXLAG + 1:
            py, ph = self._prev_half(y, h)
            prev = self._load_pair(py, ph)
            if prev is not None:
                take = min(CTX, len(prev["time"]))
                rec = {"doy": np.concatenate([prev["doy"][-take:], rec["doy"]]),
                       "hour": np.concatenate([prev["hour"][-take:], rec["hour"]]),
                       "u": np.concatenate([prev["u"][-take:], rec["u"]]),
                       "v": np.concatenate([prev["v"][-take:], rec["v"]]),
                       "true": {v: np.concatenate([prev["true"][v][-take:], rec["true"][v]])
                                for v in ("mwd", "mdww", "mdts")}}
                t = prev["time"][-take:].append(rec["time"])
                i0 = int(t.get_loc(t0))
                lo = max(0, i0 - CTX)
        if i0 - lo + 1 < MAXLAG + 1:
            return None, f"Insufficient valid history before issue time ({i0 - lo + 1} h < {MAXLAG + 1} h)"
        lo = max(lo, i0 - CTX)
        out = {"doy": rec["doy"][lo:i0 + 1], "hour": rec["hour"][lo:i0 + 1],
               "u": rec["u"][lo:i0 + 1], "v": rec["v"][lo:i0 + 1],
               "true": {k: v[lo:i0 + 1] for k, v in rec["true"].items()}}
        return out, None

    @staticmethod
    def _roll_mean(x, w):
        cc = np.cumsum(np.concatenate([np.full((1,) + x.shape[1:], x[0]), x], axis=0), axis=0)
        o = (cc[w:] - cc[:-w]) / w
        return np.concatenate([np.full((w - 1,) + x.shape[1:], o[0]), o], axis=0)

    @staticmethod
    def _sc(a):
        rad = np.deg2rad(np.where(np.isfinite(a), a, 0.0))
        return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)

    def build_feats(self, rec, vk=0, variant="h10"):
        'Build feats.'



        fam = ("h5" if variant.startswith("h5")
               else "h9" if variant.startswith("h9") else "h10")
        T = len(rec["doy"])
        n = self.n
        uv = self.windclim_at(rec["doy"], rec["hour"])
        up = ((rec["u"] - uv[:, :, 0]) / self.sc_ano).astype(np.float32)
        vp = ((rec["v"] - uv[:, :, 1]) / self.sc_ano).astype(np.float32)
        f = [np.stack([up, vp, up ** 2, vp ** 2, up * vp, np.ones_like(up)], axis=-1)]
        wl = {0: (up, vp)}
        for L in WLAGS:
            uL = np.roll(up, L, 0); uL[:L] = up[0]
            vL = np.roll(vp, L, 0); vL[:L] = vp[0]
            f.append(np.stack([uL, vL, uL ** 2, vL ** 2, uL * vL], axis=-1))
            wl[L] = (uL, vL)
        s, c = self._sc(rec["true"]["mwd" if vk == 0 else ("mdww" if vk == 1 else "mdts")])
        for L in DENSE:
            sL = np.roll(s, L, 0); sL[:L] = s[0]
            cL = np.roll(c, L, 0); cL[:L] = c[0]
            f.append(sL[..., None]); f.append(cL[..., None])
        f.append(self._roll_mean(s, 24)[..., None]); f.append(self._roll_mean(c, 24)[..., None])
        f.append(self._roll_mean(s, 72)[..., None]); f.append(self._roll_mean(c, 72)[..., None])
        for j, v2 in enumerate(("mwd", "mdww", "mdts")):
            if j == vk:
                continue
            s2, c2 = self._sc(rec["true"][v2])
            for L in SPARSE:
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
        z = np.zeros((T, 1), np.float32)

        def nb_blocks():
            se = np.concatenate([s, z], axis=1)[:, self.NBc] * self.NBm[None]
            ce = np.concatenate([c, z], axis=1)[:, self.NBc] * self.NBm[None]
            ue = np.concatenate([up, z], axis=1)[:, self.NBc] * self.NBm[None]
            ve = np.concatenate([vp, z], axis=1)[:, self.NBc] * self.NBm[None]
            f.append(se); f.append(ce); f.append(ue); f.append(ve)

        if fam == "h5":
            nb_blocks()
            F = np.concatenate(f, axis=-1).astype(np.float32)
            assert F.shape[-1] == VARIANT_DIM["h5"], F.shape
            return F

        
        f.append(s[..., None]); f.append(c[..., None])
        for j, v2 in enumerate(("mwd", "mdww", "mdts")):
            if j == vk:
                continue
            s2, c2 = self._sc(rec["true"][v2])
            for L in DENSE_SHORT:
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
        for L in DENSE_SHORT:
            uL = np.roll(up, L, 0); uL[:L] = up[0]
            vL = np.roll(vp, L, 0); vL[:L] = vp[0]
            f.append(uL[..., None]); f.append(vL[..., None])
        nb_blocks()
        
        se = np.concatenate([s, z], axis=1)[:, self.NBc] * self.NBm[None]
        ce = np.concatenate([c, z], axis=1)[:, self.NBc] * self.NBm[None]
        s2e = np.concatenate([s, z], axis=1)[:, self.NB2c] * self.NB2m[None]
        c2e = np.concatenate([c, z], axis=1)[:, self.NB2c] * self.NB2m[None]
        f.append(s2e); f.append(c2e)
        cnt5 = 1.0 + self.NBm.sum(axis=1) + self.NB2m.sum(axis=1)
        f.append(((s + (se * self.NBm).sum(axis=2) + (s2e * self.NB2m).sum(axis=2))
                  / cnt5[None, :])[..., None])
        f.append(((c + (ce * self.NBm).sum(axis=2) + (c2e * self.NB2m).sum(axis=2))
                  / cnt5[None, :])[..., None])
        cnt9 = np.maximum(self.NB9m.sum(axis=1), 1.0)
        s9e = np.concatenate([s, z], axis=1)[:, self.NB9c] * self.NB9m[None]
        c9e = np.concatenate([c, z], axis=1)[:, self.NB9c] * self.NB9m[None]
        u9e = np.concatenate([up, z], axis=1)[:, self.NB9c] * self.NB9m[None]
        v9e = np.concatenate([vp, z], axis=1)[:, self.NB9c] * self.NB9m[None]
        f.append((s9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((c9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((u9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append((v9e.sum(axis=2) / cnt9[None, :])[..., None])
        f.append(np.repeat(s.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(c.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(up.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        f.append(np.repeat(vp.mean(axis=1, keepdims=True), n, axis=1)[..., None])
        
        for L in [0] + list(WLAGS):
            uu, vv = wl[L]
            f.append((s * uu)[..., None]); f.append((s * vv)[..., None])
            f.append((c * uu)[..., None]); f.append((c * vv)[..., None])
        mag = np.sqrt(up ** 2 + vp ** 2)
        f.append((s * mag)[..., None]); f.append((c * mag)[..., None])
        if fam == "h9":
            F = np.concatenate(f, axis=-1).astype(np.float32)
            assert F.shape[-1] == VARIANT_DIM["h9"], F.shape
            return F
        
        base_ang = {}
        for j, v2 in enumerate(("mwd", "mdww", "mdts")):
            bs, bc = self.m0_sc(rec["doy"], rec["hour"], v2)
            base_ang[j] = np.arctan2(bs, bc)
        anom = {"w_u": up, "w_v": vp}
        for j, v2 in enumerate(("mwd", "mdww", "mdts")):
            s2, c2 = self._sc(rec["true"][v2])
            th2 = np.arctan2(s2, c2)
            d2 = np.arctan2(np.sin(th2 - base_ang[j]), np.cos(th2 - base_ang[j]))
            anom[f"{v2}_s"] = np.sin(d2).astype(np.float32)
            anom[f"{v2}_c"] = np.cos(d2).astype(np.float32)
        for key, X in anom.items():
            phi = self.EOF[f"eof_{key}"]
            mu = self.EOF[f"mu_{key}"]
            coef = (X - mu[None, :]) @ phi
            for k in range(coef.shape[1]):
                f.append(np.repeat(coef[:, k][:, None], n, axis=1)[..., None])
        se8 = np.concatenate([s, z], axis=1)[:, self.NB8c] * self.NB8m[None]
        ce8 = np.concatenate([c, z], axis=1)[:, self.NB8c] * self.NB8m[None]
        ue8 = np.concatenate([up, z], axis=1)[:, self.NB8c] * self.NB8m[None]
        ve8 = np.concatenate([vp, z], axis=1)[:, self.NB8c] * self.NB8m[None]
        f.append(se8); f.append(ce8); f.append(ue8); f.append(ve8)
        for j, v2 in enumerate(("mwd", "mdww", "mdts")):
            if j == vk:
                continue
            s2, c2 = self._sc(rec["true"][v2])
            for L in LONG_LAGS:
                sL = np.roll(s2, L, 0); sL[:L] = s2[0]
                cL = np.roll(c2, L, 0); cL[:L] = c2[0]
                f.append(sL[..., None]); f.append(cL[..., None])
        F = np.concatenate(f, axis=-1).astype(np.float32)
        assert F.shape[-1] == VARIANT_DIM["h10"], F.shape
        return F

    def _pred_variant(self, F, Wt, design, tgt_doy, tgt_hour):
        'Pred variant.'
        R = np.matmul(F.transpose(1, 0, 2), Wt).transpose(1, 0, 2).astype(np.float32)
        if design == "A":
            return np.mod(np.rad2deg(np.arctan2(R[:, :, 0], R[:, :, 1])), 360.0).astype(np.float32)
        nr = np.sqrt(R[:, :, 0] ** 2 + R[:, :, 1] ** 2 + 1e-12)
        rs, rc = R[:, :, 0] / nr, R[:, :, 1] / nr
        b = np.deg2rad(self.m0_deg(tgt_doy, tgt_hour))
        s1 = np.sin(b) * rc + np.cos(b) * rs
        c1 = np.cos(b) * rc - np.sin(b) * rs
        return np.mod(np.rad2deg(np.arctan2(s1, c1)), 360.0).astype(np.float32)

    def _interp(self, lat, lon, field_deg):
        'Interp.'
        li = np.clip(np.searchsorted(self._lat_sorted, lat), 1, len(self.lat) - 1)
        a0, a1 = int(self._lat_rev[li - 1]), int(self._lat_rev[li])
        fl = (lat - self._lat_sorted[li - 1]) / (self._lat_sorted[li] - self._lat_sorted[li - 1])
        lon_i = np.clip(np.searchsorted(self.lon, lon), 1, len(self.lon) - 1)
        fo = (lon - self.lon[lon_i - 1]) / (self.lon[lon_i] - self.lon[lon_i - 1])
        cs = [(a0, lon_i - 1, (1 - fl) * (1 - fo)), (a0, lon_i, (1 - fl) * fo),
              (a1, lon_i - 1, fl * (1 - fo)), (a1, lon_i, fl * fo)]
        sid = -np.ones(self.ocean.shape, int)
        sid[self.jj, self.ii] = np.arange(self.n)
        pts, wts, ok_mask = [], [], []
        for a, b, w in cs:
            pts.append(sid[a, b])
            wts.append(w)
            ok_mask.append(self.ocean[a, b])
        if all(ok_mask):
            sr = sum(w * np.sin(np.deg2rad(field_deg[p])) for p, w in zip(pts, wts))
            cr = sum(w * np.cos(np.deg2rad(field_deg[p])) for p, w in zip(pts, wts))
            deg = float(np.mod(np.rad2deg(np.arctan2(sr, cr)), 360.0))
            return deg, 'Bilinear circular interpolation (%d×%d grid points)' % (4, 4)
        
        d2 = (self.lat[self.jj] - lat) ** 2 + (self.lon[self.ii] - lon) ** 2
        k = int(np.argmin(d2))
        note = ('Target is on land or a mask boundary. Using the nearest ocean grid point (%.1f°N, %.1f°E)'
                % (self.lat[self.jj[k]], self.lon[self.ii[k]]))
        return float(field_deg[k]), note
