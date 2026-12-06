# -*- coding: utf-8 -*-
'R3a m0 rebuild.'

import os, sys, io, json, time
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3_common as C
C.setup_paths()
import numpy as np
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
OUTD = os.path.join(C.OUT, "A1_assets"); os.makedirs(OUTD, exist_ok=True)
FIELDS = ("mwd", "mdww", "mdts"); TRAIN_END, VAL_END = 201600, 210384
LEADS = (1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720)

R1 = C.R1
feat = np.load(os.path.join(R1, "e2_data", "feat.npy"), mmap_mode="r")
year = np.load(os.path.join(R1, "e2_data", "year.npy"), mmap_mode="r")
import _tx_common as tx
ax = tx.load_axis()   
doy, hour = ax["doy"].astype(float), ax["hour"].astype(float)
G = np.load(os.path.join(C.SRC_PRED, "..", "models", "grid_meta.npz")) if os.path.exists(os.path.join(C.SRC_PRED, "..", "models", "grid_meta.npz")) else None

gm = np.load(os.path.join(R1, "e1_results", "v7_weights_main.npz"))
db, hb = gm["doy_bins"].astype(float), gm["hour_bins"].astype(float)
log(f"Axis ready doy={doy.size} bins={db.size}/{hb.size}; year[TRAIN_END-1]={year[TRAIN_END-1]}")

def build():
    shapes = (len(db), len(hb), feat.shape[1])
    sum_all = np.zeros((6, shapes[0] * shapes[1], shapes[2]), np.float64)
    sum_l5 = np.zeros_like(sum_all)
    for i, y in enumerate(range(2001, 2024)):
        rows = np.flatnonzero(year[:TRAIN_END] == y)
        assert len(rows) in (8760, 8784) and np.diff(rows).max() == 1
        acc = np.zeros_like(sum_all)
        for part in np.array_split(rows, 5):
            day = (doy[part, None] - db + 182.625) % 365.25 - 182.625
            hr = (hour[part, None] - hb + 12) % 24 - 12
            kernel = np.exp(-0.5 * (day / 10) ** 2)[:, :, None] * np.exp(-0.5 * (hr / 3) ** 2)[:, None, :]
            kernel = np.ascontiguousarray(kernel.reshape(len(part), -1), np.float32)
            sc = np.ascontiguousarray(feat[part[0]:part[-1] + 1, :, :6], np.float32)
            assert np.isfinite(sc).all()
            bulk = kernel.T @ sc.reshape(len(part), -1)
            acc += bulk.reshape(-1, shapes[2], 6).transpose(2, 0, 1)
        sum_all += acc
        if i >= 18: sum_l5 += acc
        log(f"accumulated {y}")
    def normalise(values):
        r_ = {}
        for j, f in enumerate(FIELDS):
            s, c = values[2 * j:2 * j + 2]
            r = np.hypot(s, c); assert np.all(r > 0)
            r_[f"m0_s_{f}"] = (s / r).reshape(shapes).astype(np.float32)
            r_[f"m0_c_{f}"] = (c / r).reshape(shapes).astype(np.float32)
        return r_
    return normalise(sum_all), normalise(sum_l5)

def interpolate(arr, d, h):
    i = np.searchsorted(db, d).clip(1, len(db) - 1); j = np.searchsorted(hb, h).clip(1, len(hb) - 1)
    a = ((d - db[i - 1]) / (db[i] - db[i - 1])).clip(0, 1)[:, None]
    b = ((h - hb[j - 1]) / (hb[j] - hb[j - 1])).clip(0, 1)[:, None]
    return ((1 - a) * (1 - b) * arr[i - 1, j - 1] + (1 - a) * b * arr[i - 1, j] + a * (1 - b) * arr[i, j - 1] + a * b * arr[i, j])

rebuilt_path = os.path.join(OUTD, "m0_table_rebuilt.npz")
if os.path.exists(rebuilt_path) and os.environ.get("R3_M0_REBUILD") != "1":
    full, l5 = dict(np.load(rebuilt_path)), None
    log('Load the previously replayed table.')
else:
    full, l5 = build()
    np.savez_compressed(rebuilt_path, **full)
new = dict(np.load(os.path.join(C.NEW, "m0_table.npz")))
old = dict(np.load(os.path.join(R1, "e1_results", "m0_table.npz")))
rep = {"created": C.now(), "rebuild_seconds": round(time.time() - T0, 1), "component_max_abs_vs_package": {}, "component_max_abs_vs_old2019_2023": {},
       "angle_max_deg_vs_package": {}, "angle_max_deg_vs_old": {}, "l5_component_max_abs_vs_old": {}}
for k in new:
    rep["component_max_abs_vs_package"][k] = float(np.max(np.abs(new[k] - full[k])))
    rep["component_max_abs_vs_old2019_2023"][k] = float(np.max(np.abs(old[k] - full[k])))
    rep["l5_component_max_abs_vs_old"][k] = float(np.max(np.abs(old[k] - l5[k]))) if l5 is not None else None
for f in FIELDS:
    s, c = f"m0_s_{f}", f"m0_c_{f}"
    a = np.rad2deg(np.arctan2(full[s].astype(float), full[c].astype(float)))
    b = np.rad2deg(np.arctan2(new[s].astype(float), new[c].astype(float)))
    o = np.rad2deg(np.arctan2(old[s].astype(float), old[c].astype(float)))
    rep["angle_max_deg_vs_package"][f] = float(np.abs((a - b + 180) % 360 - 180).max())
    rep["angle_max_deg_vs_old"][f] = float(np.abs((a - o + 180) % 360 - 180).max())

labels = feat[TRAIN_END:VAL_END, :, :2].astype(np.float64)
assert np.isfinite(labels).all() and np.any(labels != 0, axis=2).all()
truth = np.rad2deg(np.arctan2(labels[..., 0], labels[..., 1]))
args = (doy[TRAIN_END:VAL_END], hour[TRAIN_END:VAL_END])
prior = np.rad2deg(np.arctan2(interpolate(full["m0_s_mwd"], *args), interpolate(full["m0_c_mwd"], *args)))
err = np.abs((prior - truth + 180) % 360 - 180)
common = np.arange(72, VAL_END - TRAIN_END - 720)
scores = {h: float(err[common + h].mean()) for h in LEADS}
cert = json.load(io.open(os.path.join(C.NEW, "selection_and_provenance.json"), encoding="utf-8"))
rep["val2024_by_lead_rebuilt"] = scores
rep["val2024_max_abs_diff_vs_certificate"] = max(abs(scores[h] - cert["validation_by_lead"]["all_train_2001-2023"][str(h)]) for h in LEADS)
rep["val2024_equal_mean_rebuilt"] = float(np.mean(list(scores.values())))
rep["pass_component_2e4"] = bool(all(v < 2e-4 for v in rep["component_max_abs_vs_package"].values()))
rep["pass_angle_0p01"] = bool(all(v < 0.01 for v in rep["angle_max_deg_vs_package"].values()))
rep["pass_val_match_2e5"] = bool(rep["val2024_max_abs_diff_vs_certificate"] < 2e-5)
rep["overall_pass"] = bool(rep["pass_component_2e4"] and rep["pass_angle_0p01"] and rep["pass_val_match_2e5"])
C.atomic_json(rep, os.path.join(OUTD, "A1_m0_rebuild.json"))
log(json.dumps({k: v for k, v in rep.items() if k.startswith(("pass", "val2024_equal", "val2024_max"))}, ensure_ascii=False))
log("component vs package: " + json.dumps(rep["component_max_abs_vs_package"]))
