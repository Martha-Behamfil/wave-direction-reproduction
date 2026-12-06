# -*- coding: utf-8 -*-
"""C2 step 3: hourly pairing + same-key re-output of ERA5 / M0 / proposed 1 h / 6 h (legal frozen clean chain) / 24 h
for every target hour touched by the three SCS windows; circular MAE/RMSE/median per window and pooled, with and without QC,
for peak and energy-weighted-mean direction definitions, under north-reference options, and under lag-aware vs stamp-based pairing.
Reuses the round-1 code path (T3_05_recompute_nc.py: Predictor._load_pair NetCDF record + build_feats + frozen weights).
Read-only on sources. Outputs -> OUTD."""
import os, sys, json, csv, gc, time, hashlib, datetime as dt, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
ROOT = 'local_inputs/P043/lunwen_xiugai'
E1 = os.path.join(ROOT, "e1_results"); C6 = os.path.join(E1, "_clean6h_model")
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'round_2_20261202', "out", "C2_datawell")
T3 = os.path.join(ROOT, '_second_revision_R2_20261201', 'T3_scs_field_observations')
SRC = 'local_inputs/P044/src'
sys.path.insert(0, SRC)
T0 = time.time(); LOG = []
def log(m):
    s = "[%6.0fs] %s" % (time.time() - T0, m); LOG.append(s); print(s, flush=True)
def cerr(p, a):
    d = np.abs(np.asarray(p, np.float64) - np.asarray(a, np.float64)) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def cmean2(a, b):
    return float(np.mod(np.degrees(np.arctan2(math.sin(math.radians(a)) + math.sin(math.radians(b)), math.cos(math.radians(a)) + math.cos(math.radians(b)))), 360.0))
NORTH = {"raw": 0.0, "plus11_Jan_rule": 11.0, "minus10p71_Apr_rule": -10.71}
LEADS = [1, 6, 24]
METHODS = ["ERA5", "M0", "prop_L1", "prop_L6", "prop_L24"]
W3N = ["W1_2026-01-25", "W2_2026-04-03", "W3_2026-04-05"]

RJ = json.load(open(os.path.join(OUTD, "C2_records_full.json"), encoding="utf-8"))
RECS = RJ["records"]; GRID = {k: v[0] for k, v in RJ["grid"].items()}   # (dist, pt, lat, lon)
half = [r for r in RECS if r["block_min"] not in ("", None) and float(r["block_min"]) >= 20 and r["Tp"] == r["Tp"] and str(r["Tp"]) != "nan"]
def f(x):
    try: return float(x)
    except Exception: return float("nan")
for r in half:
    r["_start"] = dt.datetime.strptime(r["block_start_utc"][:19], "%Y-%m-%dT%H:%M:%S"); r["_end"] = dt.datetime.strptime(r["block_end_utc"][:19], "%Y-%m-%dT%H:%M:%S")
    r["_centre"] = r["_start"] + (r["_end"] - r["_start"]) / 2
    r["_T"] = (r["_centre"] + dt.timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    r["_side"] = "pre" if r["_centre"] <= r["_T"] else "post"
    r["_stamp"] = dt.datetime.strptime(r["stamp_utc"][:19], "%Y-%m-%dT%H:%M:%S")
    r["_Tstamp"] = r["_stamp"].replace(minute=0, second=0, microsecond=0)
    r["_keep"] = r["decision"] == "KEEP"
log("half-hourly records: %d (keep %d)" % (len(half), sum(r["_keep"] for r in half)))
for r in half:
    log("  %s %s keep=%s block %s..%s centre %s -> T %s %s | stamp %s -> Tstamp %s | Dirp %.2f mean %.2f R %.3f | %s" % (
        r["window"][:2], r["rec_id"], r["_keep"], r["_start"].strftime("%H:%M"), r["_end"].strftime("%H:%M"), r["_centre"].strftime("%H:%M"), r["_T"].strftime("%d %H:%M"), r["_side"], r["_stamp"].strftime("%H:%M"), r["_Tstamp"].strftime("%d %H:%M"),
        f(r["Dirp_raw"]), f(r["mean_dir_raw"]), f(r["R"]), r["qc_flags"][:60]))

# ---------------------------------------------------------------- pairing rules (per window, per target hour)
def build_pairs(qc):
    """returns dict rule -> list of pair rows {window,T,rec_ids,side,offset_min,obs_peak,obs_mean,...}"""
    R = [r for r in half if (r["_keep"] or not qc)]
    out = {"A_block_ending_at_hour": [], "B_circmean_halfhours_around_hour": [], "C_block_starting_at_hour": [], "S_stamp_hour_lag_unaware": [], "S2_circmean_stamp_hour": []}
    for w in W3N:
        sub = [r for r in R if r["window"] == w]
        # lag-aware rules
        Ts = sorted(set(r["_T"] for r in sub))
        for T in Ts:
            pre = [r for r in sub if r["_T"] == T and r["_side"] == "pre"]; post = [r for r in sub if r["_T"] == T and r["_side"] == "post"]
            def cm(vals):
                vals = [v for v in vals if v == v]
                if not vals: return float("nan")
                if len(vals) == 1: return float(vals[0])
                return float(np.mod(np.degrees(np.arctan2(sum(math.sin(math.radians(a)) for a in vals), sum(math.cos(math.radians(a)) for a in vals))), 360.0))
            def offmax(rrs, ref):
                vals = []
                for r in rrs:
                    x = r["_stamp"] if ref == "stamp" else (r["_end"] if r["_side"] == "pre" else r["_start"])
                    vals.append(abs((x - T).total_seconds()) / 60.0)
                return max(vals)
            def rowp(rrs, rule, side_label=None, ref=None, note=""):
                return dict(window=w, T=T, rule=rule, rec_ids="+".join(r["rec_id"] for r in rrs), n_rec=len(rrs), side=side_label or "/".join(r["_side"] for r in rrs),
                            offset_min_max=offmax(rrs, ref),
                            obs_peak=cm([f(r["Dirp_raw"]) for r in rrs]), obs_mean=cm([f(r["mean_dir_raw"]) for r in rrs]), note=note)
            if pre: out["A_block_ending_at_hour"].append(rowp(pre, "A_block_ending_at_hour"))
            if post: out["C_block_starting_at_hour"].append(rowp(post, "C_block_starting_at_hour"))
            if pre or post: out["B_circmean_halfhours_around_hour"].append(rowp(pre + post, "B_circmean_halfhours_around_hour"))
        # stamp-based (manuscript-like) rules: record stamped T:00 ; circular mean of T:00 & T:30
        Tst = sorted(set(r["_Tstamp"] for r in sub))
        for T in Tst:
            at00 = [r for r in sub if r["_Tstamp"] == T and r["_stamp"].minute == 0]; at30 = [r for r in sub if r["_Tstamp"] == T and r["_stamp"].minute == 30]
            at08 = [r for r in sub if r["_Tstamp"] == T and r["_stamp"].minute not in (0, 30)]
            if at00 or at08: out["S_stamp_hour_lag_unaware"].append(rowp(at00 if at00 else at08, "S_stamp_hour_lag_unaware", side_label="stamp", ref="stamp"))
            if at00 or at30 or at08: out["S2_circmean_stamp_hour"].append(rowp(at00 + at30 + at08, "S2_circmean_stamp_hour", side_label="stamp", ref="stamp"))
    return out
PAIRS_QC = build_pairs(True); PAIRS_ALL = build_pairs(False)
# ---------------------------------------------------------------- shared keys: (window, T)
keys = set()
for P in (PAIRS_QC, PAIRS_ALL):
    for rule, rows in P.items():
        for r in rows: keys.add((r["window"], r["T"]))
keys = sorted(keys)
log("distinct (window, target-hour) keys across all rules: %d" % len(keys))

# ---------------------------------------------------------------- model / NetCDF record (round-1 path)
from predictor import Predictor
import lightgbm as lgb
p = Predictor(verbose=False)
feat = np.load(os.path.join(ROOT, "e2_data", "feat.npy"), mmap_mode="r"); times = np.load(os.path.join(ROOT, "e2_data", "times.npy"), mmap_mode="r")
gm = np.load(os.path.join(ROOT, "e2_data", "grid_mapping.npz")); LATN, LONN = gm["latn"].astype(np.float32), gm["lonn"].astype(np.float32)
W_L1 = np.load(os.path.join(E1, "e23_final_weights", "W_L1_h9f_A_lam0.2.npz"))["W"]
W_L24 = np.load(os.path.join(E1, "e23_final_weights", "W_L24_h10m0f_A_lam50.0.npz"))["W"]
W_L6 = np.load(os.path.join(C6, "linear_head.npz"))["W_L6"]
BETA = float(json.load(open(os.path.join(C6, "selection_frozen_before_test.json"), encoding="utf-8"))["beta"])
gbm = {c: lgb.Booster(model_str=open(os.path.join(C6, f"gbm_{c}.txt"), encoding="utf-8").read()) for c in ("sin", "cos")}
rec = p._load_pair(2026, "1-6"); rt = rec["time"]
assert np.all(np.round((rt[1:] - rt[:-1]).total_seconds().values / 3600.0).astype(int) == 1)
abs_rows = (rt.values - np.datetime64("2001-01-01T00:00:00")).astype("timedelta64[h]").astype(int)
assert np.array_equal(times[abs_rows].astype("datetime64[h]"), rt.values.astype("datetime64[h]"))
def i_of(row):
    i = int(row - abs_rows[0]); assert 0 <= i < len(rt); return i
_cache = {}
def feats_at(row):
    if row in _cache: return _cache[row]
    i = i_of(row); lo = i - 168; assert lo >= 0
    win = {k: rec[k][lo:i + 1] for k in ("doy", "hour", "u", "v")}
    win["true"] = {v: rec["true"][v][lo:i + 1] for v in ("mwd", "mdww", "mdts")}
    out = {"h10m0f": np.array(Predictor.build_feats(p, win, 0, "h10m0f")[-1]), "h9f": np.array(Predictor.build_feats(p, win, 0, "h9f")[-1])}
    assert np.isfinite(out["h10m0f"]).all() and np.isfinite(out["h9f"]).all()
    _cache[row] = out; return out
def ridge(F, W, pt):
    sc = np.einsum("f,fq->q", F[pt], W[pt]).astype(np.float32); return float(np.mod(np.degrees(np.arctan2(sc[0], sc[1])), 360.0))
def L6(F, pt):
    sc = np.einsum("f,fq->q", F[pt], W_L6[pt]).astype(np.float32)
    lin = float(np.mod(np.degrees(np.arctan2(sc[0], sc[1])), 360.0)); a = np.deg2rad(lin)
    X = np.concatenate((F[pt], np.array([np.sin(a), np.cos(a), LATN[pt], LONN[pt]], np.float32))).astype(np.float32)[None, :]
    r = float(np.degrees(np.arctan2(gbm["sin"].predict(X, num_threads=4)[0], gbm["cos"].predict(X, num_threads=4)[0])))
    return float(np.mod(lin + BETA * r, 360.0))
# verification against the frozen fixture (2026H1 part) as in round 1
VER = {}
fx = np.load(os.path.join(ROOT, '_6h_replacement_20261104', "02_clean6h_evidence", "zero_perturbation_fixture_200.npz"))
ii, gi, H10 = fx["issue_idx"].astype(int), fx["grid_id"].astype(int), fx["h10"]
hs = int(np.searchsorted(times, np.datetime64("2026-01-01T00")))
sel = [k for k in range(len(ii)) if ii[k] >= hs + 168]
dF = []; dP = []
for k in sel:
    F = feats_at(int(ii[k]))["h10m0f"][int(gi[k])]
    dF.append(float(np.abs(F.astype(np.float64) - H10[k].astype(np.float64)).max())); dP.append(float(cerr(L6(feats_at(int(ii[k]))["h10m0f"], int(gi[k])), fx["expected_prediction_deg"][k])))
VER["fixture_2026H1"] = {"n": len(sel), "feature_max_abs_delta": max(dF), "L6_pred_max_circ_diff_deg": max(dP)}
_cache.clear(); gc.collect()
log("fixture verification: " + json.dumps(VER))
WEIGHTS_SHA = {os.path.basename(fp): sha256_of(fp) for fp in [os.path.join(E1, "e23_final_weights", "W_L1_h9f_A_lam0.2.npz"), os.path.join(E1, "e23_final_weights", "W_L24_h10m0f_A_lam50.0.npz"),
               os.path.join(C6, "linear_head.npz"), os.path.join(C6, "gbm_sin.txt"), os.path.join(C6, "gbm_cos.txt"), os.path.join(C6, "selection_frozen_before_test.json"),
               os.path.join(ROOT, "e2_data", "grid_mapping.npz"), os.path.join(p.model_dir, "grid_meta.npz"), os.path.join(p.model_dir, "m0_table.npz"),
               os.path.join(p.data_dir, "WAVES", "2026_1-6_waves.nc"), os.path.join(p.data_dir, "WIND", "2026_1-6_wind.nc")]}
# consistency of bundle grid_meta with e2_data grid_mapping
G2 = np.load(os.path.join(p.model_dir, "grid_meta.npz"))
VER["bundle_vs_grid_mapping"] = {"lat_eq": bool(np.array_equal(G2["lat"], gm["lat"])), "lon_eq": bool(np.array_equal(G2["lon"], gm["lon"])), "ocean_eq": bool(np.array_equal(G2["ocean"].astype(bool), gm["ocean"].astype(bool)))}

# ---------------------------------------------------------------- recompute at the keys
KEYROWS = []
for (w, T) in keys:
    pt = GRID[w][1]; trow = int(np.searchsorted(times, np.datetime64(T.strftime("%Y-%m-%dT%H:%M:%S")))); ti = i_of(trow)
    era5 = float(rec["true"]["mwd"][ti][pt]); m0 = float(Predictor.m0_deg(p, np.array([float(rec["doy"][ti])]), np.array([float(rec["hour"][ti])]))[0, pt])
    # ERA5 cross-check from feat.npy channels 0/1 (round-1 path)
    e2 = float(np.mod(np.degrees(np.arctan2(feat[trow, pt, 0], feat[trow, pt, 1])), 360.0))
    row = dict(window=w, T=T, pt=pt, lat=GRID[w][2], lon=GRID[w][3], ERA5=era5, M0=m0, era5_featnpy=e2)
    for L in LEADS:
        irow = trow - L; fc = feats_at(irow)
        row[f"prop_L{L}"] = ridge(fc["h9f"], W_L1, pt) if L == 1 else (ridge(fc["h10m0f"], W_L24, pt) if L == 24 else L6(fc["h10m0f"], pt))
        row[f"issue_L{L}"] = str(times[irow])[:16]
    # manuscript grid for January (pt111) for the old-scheme reconciliation
    if w.startswith("W1"):
        row["ERA5_e214grid_pt111"] = float(rec["true"]["mwd"][ti][111]); row["M0_e214grid_pt111"] = float(Predictor.m0_deg(p, np.array([float(rec["doy"][ti])]), np.array([float(rec["hour"][ti])]))[0, 111])
        for L in LEADS:
            fc = feats_at(trow - L)
            row[f"prop_L{L}_e214grid_pt111"] = ridge(fc["h9f"], W_L1, 111) if L == 1 else (ridge(fc["h10m0f"], W_L24, 111) if L == 24 else L6(fc["h10m0f"], 111))
    KEYROWS.append(row)
    log("  %s %s pt%d ERA5 %.3f (feat %.3f) M0 %.2f | L1 %.2f L6 %.2f L24 %.2f" % (w[:2], T.strftime("%d %H:%M"), pt, era5, e2, m0, row["prop_L1"], row["prop_L6"], row["prop_L24"]))
KR = {(r["window"], r["T"]): r for r in KEYROWS}

# ---------------------------------------------------------------- metrics
def metrics(errs):
    e = np.asarray(errs, np.float64)
    if e.size == 0: return {"n": 0, "mae": None, "rmse": None, "median": None}
    return {"n": int(e.size), "mae": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())), "median": float(np.median(e))}
LONG = []
def evaluate(pairs, obs_def, north, label_qc):
    """pairs: list of pair rows. returns {window or 'POOLED': {method: metrics}} + distinct hours"""
    res = {}
    sub_by = {w: [r for r in pairs if r["window"] == w] for w in W3N}
    for w in W3N + ["POOLED"]:
        rows = sub_by[w] if w != "POOLED" else pairs
        res[w] = {}
        for m in METHODS:
            errs = [float(cerr(KR[(r["window"], r["T"])][m], r["obs_" + obs_def] + north)) for r in rows if r["obs_" + obs_def] == r["obs_" + obs_def]]
            res[w][m] = metrics(errs)
            LONG.append(dict(qc=label_qc, rule=rows[0]["rule"] if rows else "", obs_def=obs_def, north=north, window=w, method=m, n_hours=len(set((r["window"], str(r["T"])) for r in rows)), **{k: (round(v, 4) if v is not None else "") for k, v in res[w][m].items()}))
    return res
MET = {}
for label_qc, P in (("QC", PAIRS_QC), ("noQC", PAIRS_ALL)):
    for rule, rows in P.items():
        for od in ("peak", "mean"):
            for nname, nv in NORTH.items():
                MET[(label_qc, rule, od, nname)] = evaluate(rows, od, nv, label_qc)
        log("%s %s: %d pairs, hours per window %s" % (label_qc, rule, len(rows), {w: len(set(str(r["T"]) for r in rows if r["window"] == w)) for w in W3N}))

# ---------------------------------------------------------------- hourly main table + half-hour appendix
def pair_table(pairs, qc_label):
    out = []
    for r in pairs:
        k = KR[(r["window"], r["T"])]
        o = dict(qc=qc_label, rule=r["rule"], window=r["window"], target_hour_utc=r["T"].strftime("%Y-%m-%dT%H:%M"), rec_ids=r["rec_ids"], side=r["side"], n_rec=r["n_rec"],
                 block_start_utc=min(h["_start"] for h in half if h["rec_id"] in r["rec_ids"].split("+")).strftime("%Y-%m-%dT%H:%M"), block_end_utc=max(h["_end"] for h in half if h["rec_id"] in r["rec_ids"].split("+")).strftime("%Y-%m-%dT%H:%M"),
                 cell_id=k["pt"], cell_lat=k["lat"], cell_lon=k["lon"], gps_dist_to_cell_km=max(f(h["dist_to_cell_km"]) for h in half if h["rec_id"] in r["rec_ids"].split("+")),
                 qc_flags=" | ".join(sorted(set(h["qc_flags"] for h in half if h["rec_id"] in r["rec_ids"].split("+")))),
                 obs_peak_raw=round(r["obs_peak"], 4), obs_mean_raw=round(r["obs_mean"], 4), R_min=min(f(h["R"]) for h in half if h["rec_id"] in r["rec_ids"].split("+")),
                 ERA5=k["ERA5"], M0=k["M0"], prop_L1=k["prop_L1"], prop_L6=k["prop_L6"], prop_L24=k["prop_L24"], issue_L1=k["issue_L1"], issue_L6=k["issue_L6"], issue_L24=k["issue_L24"])
        for od in ("peak", "mean"):
            for nname, nv in NORTH.items():
                for m in METHODS:
                    o["err_%s_%s_%s" % (od, nname, m)] = round(float(cerr(k[m], r["obs_" + od] + nv)), 4)
        out.append(o)
    return out
MAIN_QC = pair_table(PAIRS_QC["A_block_ending_at_hour"], "QC") + pair_table(PAIRS_QC["B_circmean_halfhours_around_hour"], "QC") + pair_table(PAIRS_QC["C_block_starting_at_hour"], "QC") \
       + pair_table(PAIRS_QC["S_stamp_hour_lag_unaware"], "QC") + pair_table(PAIRS_QC["S2_circmean_stamp_hour"], "QC")
MAIN_ALL = pair_table(PAIRS_ALL["A_block_ending_at_hour"], "noQC") + pair_table(PAIRS_ALL["B_circmean_halfhours_around_hour"], "noQC") + pair_table(PAIRS_ALL["C_block_starting_at_hour"], "noQC") \
        + pair_table(PAIRS_ALL["S_stamp_hour_lag_unaware"], "noQC") + pair_table(PAIRS_ALL["S2_circmean_stamp_hour"], "noQC")
def wcsv(name, rows):
    if not rows: return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    with open(os.path.join(OUTD, name), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({c: (round(v, 6) if isinstance(v, float) else v) for c, v in r.items()})
wcsv("C2_hourly_pairs_all_rules_QC.csv", MAIN_QC); wcsv("C2_hourly_pairs_all_rules_noQC.csv", MAIN_ALL)
# half-hour appendix (every half-hour record with its nearest-hour fields)
APP = []
for r in half:
    T = r["_T"]
    if (r["window"], T) not in KR:
        # add key on the fly (record excluded in both sets may still be absent) -> compute
        pt = GRID[r["window"]][1]; trow = int(np.searchsorted(times, np.datetime64(T.strftime("%Y-%m-%dT%H:%M:%S")))); ti = i_of(trow)
        row = dict(window=r["window"], T=T, pt=pt, lat=GRID[r["window"]][2], lon=GRID[r["window"]][3], ERA5=float(rec["true"]["mwd"][ti][pt]), M0=float(Predictor.m0_deg(p, np.array([float(rec["doy"][ti])]), np.array([float(rec["hour"][ti])]))[0, pt]))
        for L in LEADS:
            fc = feats_at(trow - L); row[f"prop_L{L}"] = ridge(fc["h9f"], W_L1, pt) if L == 1 else (ridge(fc["h10m0f"], W_L24, pt) if L == 24 else L6(fc["h10m0f"], pt)); row[f"issue_L{L}"] = str(times[trow - L])[:16]
        KR[(r["window"], T)] = row
    k = KR[(r["window"], T)]
    o = dict(rec_id=r["rec_id"], window=r["window"], decision=r["decision"], qc_flags=r["qc_flags"], record_stamp_utc=r["stamp_utc"], block_start_utc=r["block_start_utc"], block_end_utc=r["block_end_utc"], side=r["_side"], nearest_target_hour_utc=T.strftime("%Y-%m-%dT%H:%M"),
             cell_id=k["pt"], gps_lat=f(r["gps_lat"]), gps_lon=f(r["gps_lon"]), dist_to_cell_km=f(r["dist_to_cell_km"]), dist_to_station_km=f(r["dist_to_station_km"]), move_in_block_km=f(r["move_during_block_km"]),
             Tp=f(r["Tp"]), Hs_m=f(r["Hs_m"]), Sprp=f(r["Sprp"]), Dirp_peak_raw=f(r["Dirp_raw"]), mean_dir_raw=f(r["mean_dir_raw"]), R=f(r["R"]), n_bands=r["n_bands"],
             ERA5=k["ERA5"], M0=k["M0"], prop_L1=k["prop_L1"], prop_L6=k["prop_L6"], prop_L24=k["prop_L24"])
    for od in ("peak", "mean"):
        for nname, nv in NORTH.items():
            for m in METHODS:
                o["err_%s_%s_%s" % (od, nname, m)] = round(float(cerr(k[m], f(r["Dirp_raw"] if od == "peak" else r["mean_dir_raw"]) + nv)), 4)
    APP.append(o)
wcsv("C2_halfhour_appendix.csv", APP)

# ---------------------------------------------------------------- rotation sensitivity (data-based north-reference check)
ROT = []
deltas = np.round(np.arange(-20.0, 20.01, 0.5), 2)
for w in W3N:
    for setname, rows in (("ruleA_QC", [r for r in PAIRS_QC["A_block_ending_at_hour"] if r["window"] == w]), ("all_kept_halfhours_QC", None), ("all_halfhours_noQC", None)):
        for od in ("peak", "mean"):
            if rows is not None:
                obs = [r["obs_" + od] for r in rows]; era = [KR[(r["window"], r["T"])]["ERA5"] for r in rows]
            else:
                hh = [r for r in half if r["window"] == w and (r["_keep"] if setname.startswith("all_kept") else True)]
                obs = [f(r["Dirp_raw"] if od == "peak" else r["mean_dir_raw"]) for r in hh]; era = [KR[(r["window"], r["_T"])]["ERA5"] for r in hh]
            if not obs: continue
            maes = [float(cerr(era, np.asarray(obs) + d).mean()) for d in deltas]
            kbest = int(np.argmin(maes))
            # bias of ERA5 minus buoy (circular mean of signed differences)
            diff = ((np.asarray(era) - np.asarray(obs) + 180.0) % 360.0 - 180.0)
            ROT.append(dict(window=w, set=setname, obs_def=od, n=len(obs), mae_d0=round(maes[list(deltas).index(0.0)], 3), mae_plus11=round(maes[list(deltas).index(11.0)], 3), mae_minus10p71=round(float(cerr(era, np.asarray(obs) - 10.71).mean()), 3),
                            delta_min_mae=float(deltas[kbest]), mae_at_delta_min=round(maes[kbest], 3), mean_signed_era5_minus_buoy=round(float(np.degrees(np.arctan2(np.sin(np.deg2rad(diff)).mean(), np.cos(np.deg2rad(diff)).mean()))), 3),
                            curve=";".join("%.1f:%.2f" % (d, m) for d, m in zip(deltas, maes) if abs(d * 2) % 2 == 0)))
wcsv("C2_rotation_sensitivity.csv", ROT)

# ---------------------------------------------------------------- reconciliation with the old 36 pairs (e202 -> e204 <90 -> e214)
e202 = json.load(open(os.path.join(E1, "e202_buoy_era5.json"), encoding="utf-8")); e204 = json.load(open(os.path.join(E1, "e204_buoy_model_validation.json"), encoding="utf-8"))
def utc_of(r):
    td = dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M"); return td - dt.timedelta(hours=8) if r["month"] == 1 else td
m204 = {utc_of(r).strftime("%Y-%m-%dT%H:%M"): r for r in e204}
RECON = []
byrec = {r["stamp_utc"][:16]: r for r in half}
for r in e202:
    tu = utc_of(r); key = tu.strftime("%Y-%m-%dT%H:%M"); w = "W1_2026-01-25" if r["month"] == 1 else ("W2_2026-04-03" if tu.day == 3 else "W3_2026-04-05")
    in36 = key in m204; mine = byrec.get(key)
    RECON.append(dict(window=w, e202_time_as_stored=r["time"], record_stamp_utc=key, e202_buoy_dir=r["buoy_dir"], e202_era5_dir=r["era5_dir"], e202_diff=r.get("diff"), in_e204_36="Y" if in36 else "N",
                      removed_by_diff_lt90_filter=("N" if in36 else "Y"), matched_new_rec_id=mine["rec_id"] if mine else "", new_decision=mine["decision"] if mine else "NO RAW RECORD",
                      new_qc_flags=mine["qc_flags"] if mine else "", new_Dirp_peak_raw=mine["Dirp_raw"] if mine else "", new_mean_dir_raw=round(f(mine["mean_dir_raw"]), 3) if mine else "",
                      new_block_start=mine["block_start_utc"] if mine else "", new_block_end=mine["block_end_utc"] if mine else "",
                      old_target_hour=key[:13] + ":00", new_target_hour_lag_aware=(mine["_T"].strftime("%Y-%m-%dT%H:00") if mine else ""),
                      e202_minus_new_peak=(round(float(cerr(r["buoy_dir"], f(mine["Dirp_raw"]))), 3) if mine else ""), e202_minus_new_mean=(round(float(cerr(r["buoy_dir"], f(mine["mean_dir_raw"]))), 3) if mine else "")))
wcsv("C2_reconciliation_old_e202_e204.csv", RECON)
# newly appearing target hours (lag-aware QC rule A) vs old stamp hours
OLDH = {w: sorted(set(k[:13] + ":00" for k in m204 if (("W1_2026-01-25" if m204[k]["month"] == 1 else ("W2_2026-04-03" if k[8:10] == "03" else "W3_2026-04-05")) == w))) for w in W3N}
NEWH = {w: sorted(set(r["T"].strftime("%Y-%m-%dT%H:00") for r in PAIRS_QC["A_block_ending_at_hour"] if r["window"] == w)) for w in W3N}
NEWH_S = {w: sorted(set(r["T"].strftime("%Y-%m-%dT%H:00") for r in PAIRS_QC["S_stamp_hour_lag_unaware"] if r["window"] == w)) for w in W3N}

# ---------------------------------------------------------------- summary tables for the report
SUMM = {"weights_sha256": WEIGHTS_SHA, "beta": BETA, "verification": VER, "north_options": NORTH,
        "rules": {"A_block_ending_at_hour": "MAIN (lag-aware): per target hour T use the QC-passed 30-min record whose block ENDS at T (W1: buoy-clock record stamped T:00; W2/W3: HG1 .his row stamped T+30). First W1 record [00:48,01:08] used for T=01:00 (end offset +8 min)",
                  "B_circmean_halfhours_around_hour": "alternative (lag-aware): pre-defined circular mean (equal weights) of the QC-passed records with blocks in [T-30,T+30]; one record if only one exists",
                  "C_block_starting_at_hour": "alternative (lag-aware): record whose block STARTS at T (W1: stamp T:30; W2/W3: .his stamp T+60)",
                  "S_stamp_hour_lag_unaware": "manuscript-like: record stamped T:00 (floor-to-hour of the receiver/buoy stamp), i.e. ignoring the MkIII label lag",
                  "S2_circmean_stamp_hour": "manuscript-like alternative: circular mean of records stamped T:00 and T:30"},
        "metrics": {("|".join(k)): v for k, v in MET.items()}, "old_hours": OLDH, "new_hours_ruleA": NEWH, "new_hours_ruleS": NEWH_S,
        "pairs_QC": {k: [{kk: (vv.strftime("%Y-%m-%dT%H:%M") if isinstance(vv, dt.datetime) else vv) for kk, vv in r.items()} for r in v] for k, v in PAIRS_QC.items()},
        "keyrows": [{kk: (vv.strftime("%Y-%m-%dT%H:%M") if isinstance(vv, dt.datetime) else vv) for kk, vv in r.items()} for r in KEYROWS]}
json.dump(SUMM, open(os.path.join(OUTD, "C2_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
open(os.path.join(OUTD, "C2_03_pairs_metrics_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
log("done")
