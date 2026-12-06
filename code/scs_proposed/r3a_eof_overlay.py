# -*- coding: utf-8 -*-
'R3a eof overlay.'


import os, sys, io, json, time
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3_common as C
C.setup_paths()
import numpy as np
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
OUTD = os.path.join(C.OUT, "A1_assets")
FIELDS = ("mwd", "mdww", "mdts"); TRAIN_END = 201600; CHUNK = 2000

import _tx_common as tx
ax = tx.load_axis()
feat, doy, hour = ax["feat"], ax["doy"], ax["hour"]
p = ax["p"]
legacy = dict(p.EOF)                      
new_tab = dict(np.load(os.path.join(C.NEW, "m0_table.npz")))
reb_tab = dict(np.load(os.path.join(OUTD, "m0_table_rebuilt.npz")))
log('Time axis and previous basis ready')

def anomaly(table, start, stop, field):
    i = 2 * FIELDS.index(field)
    raw = feat[start:stop, :, i:i + 2]
    angle = np.mod(np.rad2deg(np.arctan2(raw[:, :, 0], raw[:, :, 1])), 360).astype(np.float32)
    s, c = p._sc(angle)
    bs, bc = p.m0_sc(doy[start:stop], hour[start:stop], field) if False else _m0_sc(table, doy[start:stop], hour[start:stop], field)
    d = np.arctan2(s, c) - np.arctan2(bs, bc)
    d = np.arctan2(np.sin(d), np.cos(d))
    return np.sin(d).astype(np.float32), np.cos(d).astype(np.float32)

def _m0_sc(table, d, h, field):
    'M0 sc.'
    gm = np.load(os.path.join(C.R1, "e1_results", "v7_weights_main.npz"))
    db, hb = gm["doy_bins"].astype(float), gm["hour_bins"].astype(float)
    s = _interp(table[f"m0_s_{field}"], d, h, db, hb); c = _interp(table[f"m0_c_{field}"], d, h, db, hb)
    return s.astype(np.float32), c.astype(np.float32)

def _interp(arr, d, h, db, hb):
    i = np.searchsorted(db, d).clip(1, len(db) - 1); j = np.searchsorted(hb, h).clip(1, len(hb) - 1)
    a = ((d - db[i - 1]) / (db[i] - db[i - 1])).clip(0, 1)[:, None]
    b = ((h - hb[j - 1]) / (hb[j] - hb[j - 1])).clip(0, 1)[:, None]
    return ((1 - a) * (1 - b) * arr[i - 1, j - 1] + (1 - a) * b * arr[i - 1, j] + a * (1 - b) * arr[i, j - 1] + a * b * arr[i, j]).astype(np.float32)

def fit_basis(table):
    n = feat.shape[1]
    result = {k: v for k, v in legacy.items() if k.endswith(("w_u", "w_v"))}
    for field in FIELDS:
        mean = np.zeros((2, n)); gram = np.zeros((2, n, n))
        for start in range(0, TRAIN_END, CHUNK):
            for j, a in enumerate(anomaly(table, start, min(start + CHUNK, TRAIN_END), field)):
                vals = a.astype(np.float64)
                mean[j] += vals.sum(axis=0); gram[j] += vals.T @ vals
        for j, comp in enumerate(("s", "c")):
            name = f"{field}_{comp}"
            mu = mean[j] / TRAIN_END
            w, vec = np.linalg.eigh(gram[j] / TRAIN_END - np.outer(mu, mu))
            top = vec[:, np.argsort(w)[::-1][:4]]
            signs = np.sign((top * legacy[f"eof_{name}"]).sum(axis=0)); assert np.all(signs)
            result[f"eof_{name}"] = (top * signs).astype(np.float32)
            result[f"mu_{name}"] = mu.astype(np.float32)
        log(f"EOF fitted {field} (table={'pkg' if table is new_tab else 'rebuilt'})")
    return result

def project(table, basis):
    coef = np.empty((len(doy), 24), np.float32)
    for start in range(0, len(doy), CHUNK):
        stop = min(start + CHUNK, len(doy)); off = 0
        for field in FIELDS:
            for vals in anomaly(table, start, stop, field):
                name = f"{field}_s" if off % 8 < 4 else f"{field}_c"
                name = f"{field}_{'s' if (off % 8) < 4 else 'c'}"
                coef[start:stop, off:off + 4] = (vals - basis[f"mu_{name}"]) @ basis[f"eof_{name}"]
                off += 4
    return coef

pkg_basis = dict(np.load(os.path.join(C.NEW, "eof_basis_h10.npz")))
pkg_coef = np.load(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"), mmap_mode="r")
rep = {"created": C.now(), "eof_vec_max_abs_vs_package": {}, "mu_max_abs_vs_package": {}, "wind_unchanged": bool(all(np.array_equal(pkg_basis[k], legacy[k]) for k in ("eof_w_u", "eof_w_v")))}
for k in pkg_basis:
    if k.startswith(("eof_mwd", "eof_mdww", "eof_mdts")): rep["eof_vec_max_abs_vs_package"][k] = float(np.max(np.abs(pkg_basis[k] - None))) if False else None
basis_reb = fit_basis(reb_tab)
for k in basis_reb:
    if k.startswith("eof_") and not k.endswith(("w_u", "w_v")):
        rep["eof_vec_max_abs_vs_package"][k] = float(np.max(np.abs(pkg_basis[k].astype(float) - basis_reb[k].astype(float))))
    elif k.startswith("mu_") and "w_" not in k:
        rep["mu_max_abs_vs_package"][k] = float(np.max(np.abs(pkg_basis[k].astype(float) - basis_reb[k].astype(float))))
coef_reb = project(reb_tab, basis_reb)
coef_pkg = project(new_tab, pkg_basis)                      
d_pkg = np.abs(coef_pkg - np.asarray(pkg_coef)); d_reb = np.abs(coef_reb - np.asarray(pkg_coef))
rep["coef_max_abs_package_basis_local_projection"] = float(d_pkg.max())
rep["coef_max_abs_local_refit_basis"] = float(d_reb.max())
rep["coef_max_abs_by_col_local_refit"] = [float(x) for x in d_reb.max(axis=0)]
rep["coef_all_finite"] = bool(np.isfinite(coef_reb).all())
rep["pass"] = bool(d_pkg.max() < 1e-4 and d_reb.max() < 5e-4 and rep["wind_unchanged"])
np.save(os.path.join(OUTD, "h10_m0_cols_rebuilt.npy"), coef_reb)
C.atomic_json(rep, os.path.join(OUTD, "A1_eof_overlay.json"))
log(json.dumps({k: v for k, v in rep.items() if k in ("coef_max_abs_package_basis_local_projection", "coef_max_abs_local_refit_basis", "wind_unchanged", "pass")}, ensure_ascii=False))
log("eof vec diffs: " + json.dumps({k: v for k, v in rep["eof_vec_max_abs_vs_package"].items() if v is not None}))
