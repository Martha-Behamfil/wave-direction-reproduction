# -*- coding: utf-8 -*-
'T1a time axis.'






import sys, os, json, time, csv, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

ROOT = 'local_inputs/P018/lunwen_xiugai'
OUT = os.path.join(ROOT, '_second_revision_R2_20261201', 'T1_short_lead_comparison')
sys.path.insert(0, ROOT); os.chdir(ROOT)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

from _tx_common import load_axis, channel_stats, make_build_hist, make_build_aux, CTX, HIST_C, AUX_DIM, NORM_SPEC
LEADS = [1, 3, 6, 12, 24, 48, 72]
TE_LO, AXIS_END = 210384, 223376
times = np.load("e2_data/times.npy")
def tstr(i): return str(times[int(i)])[:16]
def deg(s, c): return np.degrees(np.arctan2(np.asarray(s, dtype=np.float64), np.asarray(c, dtype=np.float64))) % 360.0
def circ_err(p, a):
    d = np.abs(p - a) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

log('Loading time axis (load_axis) ...')
ax = load_axis()
log(f"Time axis ready: T={ax['T']} n={ax['n']} tr_hi={ax['tr_hi']} te_lo={ax['te_lo']}")
feat = ax["feat"]
mean, std = channel_stats(ax)
build_hist = make_build_hist(ax, mean, std)
build_aux, build_aux_chunked = make_build_aux(ax)
p = ax["p"]
PRED_FILE = os.path.abspath(sys.modules[type(p).__module__].__file__)      
summary = {"code": {"_tx_common.py": sha(os.path.join(ROOT, "_tx_common.py")), "predictor.py": sha(PRED_FILE),
                    "predictor_py_path": PRED_FILE},
           "norm_spec": NORM_SPEC, "channel_mean": mean.tolist(), "channel_std": std.tolist(),
           "predictor_model_dir": p.model_dir,
           "predictor_assets": {},
           "axis": {"T": int(ax["T"]), "n": int(ax["n"]), "tr_hi": int(ax["tr_hi"]), "te_lo": int(ax["te_lo"]),
                    "time_first": tstr(0), "time_te_lo": tstr(ax["te_lo"]), "time_last": tstr(ax["T"] - 1)}}
for fn in ("grid_meta.npz", "eof_basis_h10.npz", "m0_table.npz", "manifest.json"):
    fp = os.path.join(p.model_dir, fn)
    if os.path.isfile(fp):
        summary["predictor_assets"][fn] = {"sha256": sha(fp), "size": os.path.getsize(fp)}
G = np.load(os.path.join(p.model_dir, "grid_meta.npz"))
summary["predictor_grid_meta"] = {k: (G[k].shape.__str__(), str(G[k].dtype)) for k in G.keys()}
for k in ("sc_ano",):
    if k in G: summary["sc_ano"] = float(G[k])
if "wind_clim" in G: summary["wind_clim_shape"] = list(G["wind_clim"].shape)
if "doy_bins" in G: summary["doy_bins_n"] = int(G["doy_bins"].size)
if "hour_bins" in G: summary["hour_bins_n"] = int(G["hour_bins"].size)
man = json.load(open(os.path.join(p.model_dir, "manifest.json"), encoding="utf-8"))
summary["predictor_manifest_keys"] = list(man.keys())
for k in man:
    v = man[k]
    if not isinstance(v, (dict, list)) or len(json.dumps(v)) < 400:
        summary.setdefault("predictor_manifest", {})[k] = v


keys = list(csv.DictReader(open(os.path.join(OUT, "T1_keys20.csv"), encoding="utf-8-sig")))
log(f" 20key: {len(keys)}")
rows_inputs, rows_axis = [], []
col_lag = lambda k: (21 + 2 * (k - 1), 22 + 2 * (k - 1))     
COL_CUR = (105, 106)
for kk in keys:
    t, g = int(kk["issue_idx"]), int(kk["grid_id"])
    tt = np.array([t]); gg = np.array([g])
    H = build_hist(tt, gg)[0]                                   
    A_tr = build_aux(tt, gg)[0].astype(np.float64)              
    A_va = build_aux_chunked(tt.astype(np.int64), gg).astype(np.float64)[0]   
    last = H[-1, :2] * std[:2] + mean[:2]                       
    feat_tm1 = feat[t - 1, g, 0:2].astype(np.float64); feat_t = feat[t, g, 0:2].astype(np.float64)
    feat_t24 = feat[t - 24, g, 0:2].astype(np.float64)
    chk = {
        "key_id": int(kk["key_id"]), "season_tag": kk["season_tag"], "issue_idx": t, "issue_time": tstr(t), "grid_id": g,
        "lat": float(kk["lat"]), "lon": float(kk["lon"]),
        "dl_hist_first_idx": t - CTX, "dl_hist_first_time": tstr(t - CTX), "dl_hist_last_idx": t - 1, "dl_hist_last_time": tstr(t - 1),
        "feat_t1_sin": float(feat_tm1[0]), "feat_t1_cos": float(feat_tm1[1]),
        "dl_hist_last_sin_unstd": float(last[0]), "dl_hist_last_cos_unstd": float(last[1]),
        "dl_hist_last_vs_feat_t1_maxabs": float(np.abs(last - feat_tm1).max()),
        "dl_hist_last_dir_deg": float(deg(last[0], last[1])), "dir_t1_deg": float(deg(*feat_tm1)),
        "aux_train_vs_val_path_maxabs_all358": float(np.abs(A_tr - A_va).max()),
        "aux_cur_sin": float(A_tr[COL_CUR[0]]), "aux_cur_cos": float(A_tr[COL_CUR[1]]),
        "aux_cur_vs_feat_t_maxabs": float(np.abs(A_tr[list(COL_CUR)] - feat_t).max()),
        "aux_cur_dir_deg": float(deg(A_tr[COL_CUR[0]], A_tr[COL_CUR[1]])),
        "aux_lag1_vs_feat_t1_maxabs": float(np.abs(A_tr[list(col_lag(1))] - feat_tm1).max()),
        "aux_lag24_vs_feat_t24_maxabs": float(np.abs(A_tr[list(col_lag(24))] - feat_t24).max()),
        "pers_dir_deg": float(deg(*feat_t)),
        "ar24_paper_lag_first_idx": t, "ar24_paper_lag_last_idx": t - 23,
        "ar24_v7_lag_first_idx": t - 1, "ar24_v7_lag_last_idx": t - 24,
        "h10_lag_first_idx": t - 1, "h10_lag_last_idx": t - 24,
        "aux_keys_finite": int(np.isfinite(A_tr).sum()), "hist_keys_finite": int(np.isfinite(H).sum()),
        "n_aux_keys": int(A_tr.size), "n_hist_keys": int(H.size),
    }
    rows_inputs.append(chk)
    for L in LEADS:
        truth = float(deg(feat[t + L, g, 0], feat[t + L, g, 1]))
        e_copy_t = float(circ_err(chk["aux_cur_dir_deg"], truth))
        e_pers_t = float(circ_err(chk["pers_dir_deg"], truth))
        e_hist = float(circ_err(chk["dl_hist_last_dir_deg"], truth))
        rows_axis.append({"key_id": chk["key_id"], "season_tag": chk["season_tag"], "lead_h": L,
                          "issue_idx": t, "issue_time": chk["issue_time"], "grid_id": g,
                          "target_idx": t + L, "target_time": tstr(t + L), "truth_deg": round(truth, 4),
                          "pred_copy_from_aux_current_deg": round(chk["aux_cur_dir_deg"], 4), "err_copy_aux_deg": round(e_copy_t, 4),
                          "pred_persistence_t_deg": round(chk["pers_dir_deg"], 4), "err_persistence_t_deg": round(e_pers_t, 4),
                          "pred_from_dl_hist_last_t1_deg": round(chk["dl_hist_last_dir_deg"], 4), "err_hist_last_t1_deg": round(e_hist, 4),
                          "copy_vs_pers_absdiff": round(abs(e_copy_t - e_pers_t), 6)})
with open(os.path.join(OUT, "T1a_keys20_inputs_check.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_inputs[0].keys())); w.writeheader(); w.writerows(rows_inputs)
with open(os.path.join(OUT, "T1a_keys20_time_axis.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_axis[0].keys())); w.writeheader(); w.writerows(rows_axis)
A = {k: max(r[k] for r in rows_inputs) for k in
     ("dl_hist_last_vs_feat_t1_maxabs", "aux_train_vs_val_path_maxabs_all358", "aux_cur_vs_feat_t_maxabs",
      "aux_lag1_vs_feat_t1_maxabs", "aux_lag24_vs_feat_t24_maxabs")}
log(f"20key ( keymaximum absolute difference): {A}")
log(f" auxcurrentwave direction vs feat[t]: {A['aux_cur_vs_feat_t_maxabs']:.3e} | DLend vs feat[t-1]: {A['dl_hist_last_vs_feat_t1_maxabs']:.3e} | TrainingpathvsValidationpath(358 ): {A['aux_train_vs_val_path_maxabs_all358']:.3e}")
summary["keys20_maxabs"] = A
summary["keys20_usable"] = {"n_keys": len(rows_inputs), "aux_finite": int(sum(r["aux_keys_finite"] == r["n_aux_keys"] for r in rows_inputs)),
                            "hist_finite": int(sum(r["hist_keys_finite"] == r["n_hist_keys"] for r in rows_inputs)),
                            "copy_eq_persistence_within_1e-4deg": int(max(x["copy_vs_pers_absdiff"] for x in rows_axis) < 1e-4)}


issues_all = np.arange(TE_LO, AXIS_END)                      
n_i = len(issues_all)
cur_sc = np.zeros((n_i, ax["n"], 2), dtype=np.float32)       
lag1_sc = np.zeros((n_i, ax["n"], 2), dtype=np.float32)      
lag24_sc = np.zeros((n_i, ax["n"], 2), dtype=np.float32)     
doy, hour, _u, _v, _true = ax["doy"], ax["hour"], ax["_u"], ax["_v"], ax["_true"]
CHW = 400
for a in range(0, n_i, CHW):
    b = min(n_i, a + CHW)
    lo = int(issues_all[a]) - CTX; j1 = int(issues_all[b - 1]) + 1
    win = {"doy": doy[lo:j1], "hour": hour[lo:j1], "u": _u[lo:j1], "v": _v[lo:j1],
           "true": {k: vv[lo:j1] for k, vv in _true.items()}}
    F = p.build_feats(win, 0, "h10")[CTX:, :, :]              
    cur_sc[a:b] = F[:, :, COL_CUR[0]:COL_CUR[1] + 1]
    lag1_sc[a:b] = F[:, :, col_lag(1)[0]:col_lag(1)[1] + 1]
    lag24_sc[a:b] = F[:, :, col_lag(24)[0]:col_lag(24)[1] + 1]
    del F, win
    if a % 2000 == 0: log(f" full windowh10 {a}/{n_i}")
log('full window h10 currentwave direction Complete')
np.savez_compressed(os.path.join(OUT, "T1a_aux_current_sc_fullwindow.npz"), issue_idx=issues_all.astype(np.int32),
                    aux_current_sin=cur_sc[:, :, 0], aux_current_cos=cur_sc[:, :, 1])

f_all = np.asarray(feat[TE_LO:AXIS_END, :, 0:2], dtype=np.float32)
f_m1 = np.asarray(feat[TE_LO - 1:AXIS_END - 1, :, 0:2], dtype=np.float32)
f_m24 = np.asarray(feat[TE_LO - 24:AXIS_END - 24, :, 0:2], dtype=np.float32)
d_cur = float(np.abs(cur_sc - f_all).max()); d_l1 = float(np.abs(lag1_sc - f_m1).max()); d_l24 = float(np.abs(lag24_sc - f_m24).max())
log(f"full windowverification: aux[105:107] vs feat[t] maxabs={d_cur:.3e} | aux[21:23] vs feat[t-1] maxabs={d_l1:.3e} | aux[67:69] vs feat[t-24] maxabs={d_l24:.3e}")

rng = np.random.default_rng(20261201)
sel = rng.choice(n_i, size=3000, replace=False); gsel = rng.integers(0, ax["n"], size=3000)
tq = issues_all[sel].astype(np.int64)
Aq = build_aux_chunked(tq, gsel.astype(np.int64)).astype(np.float64)
d_q = float(np.abs(Aq[:, COL_CUR[0]:COL_CUR[1] + 1] - cur_sc[sel, gsel].astype(np.float64)).max())
d_q1 = float(np.abs(Aq[:, col_lag(1)[0]:col_lag(1)[1] + 1] - lag1_sc[sel, gsel].astype(np.float64)).max())
log(f" _tx_common.build_aux_chunked(358 path) 3000 keyverification: currentwave direction maxabs={d_q:.3e} | lag1 maxabs={d_q1:.3e}")
del Aq


copy_aux_deg = deg(cur_sc[:, :, 0], cur_sc[:, :, 1])          
Hlast = np.nan_to_num((f_m1[:, :, :].astype(np.float32) - mean[None, None, :2]) / std[None, None, :2], 0.0)
hist_last_deg = deg(Hlast[:, :, 0] * std[0] + mean[0], Hlast[:, :, 1] * std[1] + mean[1])
pers_t_deg = deg(f_all[:, :, 0], f_all[:, :, 1])
pers_t1_deg = deg(f_m1[:, :, 0], f_m1[:, :, 1])
del Hlast
res = {}
valid = np.isfinite(np.asarray(feat[:, :, 0:2])).all(axis=2)
for L in LEADS:
    nL = AXIS_END - L - TE_LO
    truth = deg(np.asarray(feat[TE_LO + L:AXIS_END, :, 0]), np.asarray(feat[TE_LO + L:AXIS_END, :, 1]))   # (nL, 563)
    vok = valid[TE_LO + L:AXIS_END]
    n_by = vok.sum(axis=1).astype(np.int32)
    tot = {}
    for name, pr in (("persistence_t", pers_t_deg[:nL]), ("persistence_t_minus_1", pers_t1_deg[:nL]),
                     ("copy_dl_hist_last_row", hist_last_deg[:nL]), ("copy_aux_current", copy_aux_deg[:nL])):
        e = circ_err(pr, truth)
        tot[name] = (np.where(vok, e, 0.0).sum(axis=1), float(np.where(vok, e, 0.0).sum() / vok.sum()))
    res[L] = {name: {"mae": round(v[1], 6), "n": int(vok.sum())} for name, v in tot.items()}
    res[L]["n_issues"] = int(nL); res[L]["issue_range"] = [int(TE_LO), int(AXIS_END - L - 1)]
    np.savez_compressed(os.path.join(OUT, f"T1a_fullwindow_perissue_L{L}.npz"), issue_idx=np.arange(TE_LO, AXIS_END - L, dtype=np.int32),
                        n_by_issue=n_by,
                        persistence_t_error_total=tot["persistence_t"][0], persistence_t_minus_1_error_total=tot["persistence_t_minus_1"][0],
                        copy_dl_hist_last_row_error_total=tot["copy_dl_hist_last_row"][0], copy_aux_current_error_total=tot["copy_aux_current"][0])
    log(f"  L{L}: Persistence(t)={res[L]['persistence_t']['mae']:.4f}° Persistence(t-1)={res[L]['persistence_t_minus_1']['mae']:.4f}° "
        f"DLend ={res[L]['copy_dl_hist_last_row']['mae']:.4f}° currentwave direction ={res[L]['copy_aux_current']['mae']:.4f}° n={int(vok.sum()):,}")
summary["fullwindow"] = {str(k): v for k, v in res.items()}
summary["fullwindow_checks"] = {"aux_cur_vs_feat_t_maxabs": d_cur, "aux_lag1_vs_feat_t_minus_1_maxabs": d_l1,
                                "aux_lag24_vs_feat_t_minus_24_maxabs": d_l24, "aux_chunked_path_3000keys_cur_maxabs": d_q,
                                "aux_chunked_path_3000keys_lag1_maxabs": d_q1,
                                "valid_ratio_axis": float(valid.mean()),
                                "copy_aux_vs_persistence_t_max_angle_diff_deg": float(circ_err(copy_aux_deg, pers_t_deg).max()),
                                "histlast_vs_persistence_t1_max_angle_diff_deg": float(circ_err(hist_last_deg, pers_t1_deg).max())}
summary["h10_column_map"] = {"0-1": 'current wind anomalies up and vp', "6-20": 'wind anomaly lags at 3, 24 and 72 h (5 columns each)', "21-68": 'wave-direction lags 1 through 24 h (sine and cosine)',
                             "69-72": '24 h and 72 h rolling means of wave direction', "73-104": 'sparse mdww and mdts lags', "105-106": 'sine and cosine of wave direction at issue',
                             "107-154": 'hourly mdww and mdts lags from 1 to 12 h', "155-178": 'hourly wind anomaly lags from 1 to 12 h', "179-210": 'eight neighbouring directions (se, ce, ue, ve)',
                             "211-242": 'two neighbourhood rings', "243-252": '5×5, 9×9 and whole-region means', "253-270": 'wind–wave interaction', "271-302": 'EOF modes (eight quantities × four modes)',
                             "303-334": 'eight-direction ring', "335-346": 'long mdww and mdts lags at 96, 120 and 168 h'}
json.dump(summary, open(os.path.join(OUT, "T1a_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log('Complete → T1a_summary.json')
