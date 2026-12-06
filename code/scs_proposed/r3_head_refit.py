# -*- coding: utf-8 -*-
'R3 head refit.'







import os, sys, io, json, time, hashlib, gc
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3_common as C
C.setup_paths()
import numpy as np
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
def sha(p): return C.sha256_file(p)
OUTD = os.path.join(C.OUT, "A2_heads"); os.makedirs(OUTD, exist_ok=True)
HEADD = os.path.join(C.RUNS, "heads"); os.makedirs(HEADD, exist_ok=True)
LEADS = [6, 12, 24, 48, 72]
FINE = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
COARSE = [1.0, 5.0, 25.0, 100.0]
FORMAL_LAM = {6: 1.0, 12: 25.0, 24: 50.0, 48: 50.0, 72: 100.0}
LAMGRID = {6: FINE, 12: COARSE, 24: FINE, 48: FINE, 72: COARSE}
R = lambda a, b: list(range(a, b))
CONST = [5]
WIND = R(0, 21) + R(155, 179) + R(195, 211) + [247, 248] + [251, 252] + R(271, 279) + R(319, 335)
WAVE = R(21, 73) + R(73, 105) + [105, 106] + R(107, 155) + R(179, 195) + R(211, 243) + [243, 244, 245, 246] + [249, 250] + R(279, 303) + R(303, 319) + R(335, 347)
NBH = R(179, 253) + R(303, 335); M0REL = R(279, 303)
ARMS6 = {"full": R(0, 347), "wave_only": CONST + WAVE, "noM0relative": sorted(set(R(0, 347)) - set(M0REL)), "noNeighbourhood": sorted(set(R(0, 347)) - set(NBH))}

ax = None; import _tx_common as tx
log('Loading time axis ...'); ax = tx.load_axis(); log('Time axis ready')
cache, ccfg = C.get_cache()
coef = np.load(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"), mmap_mode="r")
SLOT = np.arange(279, 303)
p = ax["p"]
p.M0 = dict(np.load(os.path.join(C.NEW, "m0_table.npz")))       
p.EOF = dict(np.load(os.path.join(C.NEW, "eof_basis_h10.npz")))
feat = ax["feat"]; n = 563; FH = 347
def overlay_rows(rows):
    'Overlay rows.'
    F = np.empty((len(rows), n, FH), np.float32)
    PALL = np.arange(n)
    for i, t in enumerate(rows):
        Fi = cache.gather(np.full(n, t), PALL)
        Fi[:, SLOT] = coef[t]
        F[i] = Fi
    return F

if os.environ.get("R3_SKIP_MOMENTS") != "1":
    XtX = np.zeros((n, FH, FH)); Xty = np.zeros((len(LEADS), n, FH, 2)); n_rows = 0; files = []
    row0 = 0
    def trunc(v, m):
        if isinstance(v, dict): return {k: trunc(x, m) for k, x in v.items()}
        return v[:m]
    for y in range(2001, 2024):
        for h in ("1-6", "7-12"):
            rec = p._load_pair(y, h)
            T = len(rec["doy"]); tmax = T - 720
            assert np.array_equal(rec["doy"][:8], ax["doy"][row0:row0 + 8]) and np.array_equal(rec["hour"][-8:], ax["hour"][row0 + T - 8:row0 + T])
            idx_f = np.arange(72, tmax)[::12]                     
            F = p.build_feats(trunc(rec, tmax), 0, "h10")[idx_f]  
            idx = idx_f + row0
            del rec
            for li, L in enumerate(LEADS):
                aL = ax["_true"]["mwd"][idx + L]; ok = np.isfinite(aL)
                sw = np.sqrt(ok.astype(np.float32)); Fw = F * sw[..., None]
                rad = np.deg2rad(np.where(ok, aL, 0.0))
                XtX += np.einsum('tnf,tng->nfg', Fw, Fw, optimize=True)
                Xty[li, :, :, 0] += np.einsum('tnf,tn->nf', Fw, np.sin(rad) * sw)
                Xty[li, :, :, 1] += np.einsum('tnf,tn->nf', Fw, np.cos(rad) * sw)
            n_rows += len(idx); files.append({"year": y, "half": h, "T": int(T), "idx": int(len(idx)), "row0": int(row0)})
            row0 += T
            del F; gc.collect()
            log(f"  {y}-{h}: idx={len(idx)} total={n_rows}")
    assert row0 == 201600
    np.savez(os.path.join(HEADD, "R3_moments_h10m0full_sub12.npz"), XtX=XtX, Xty=Xty, leads=np.array(LEADS), n_rows=np.array(n_rows))
    moments_sha = sha(os.path.join(HEADD, "R3_moments_h10m0full_sub12.npz"))
    log(f"Training moments complete. n_rows={n_rows} sha={moments_sha[:16]}")
else:
    z = np.load(os.path.join(HEADD, "R3_moments_h10m0full_sub12.npz")); XtX, Xty = z["XtX"], z["Xty"]; n_rows = int(z["n_rows"])
    moments_sha = sha(os.path.join(HEADD, "R3_moments_h10m0full_sub12.npz"))
    log(f"Loaded training moments without recalculation. n_rows={n_rows}")
def deg(s, c): return np.degrees(np.arctan2(np.asarray(s, np.float64), np.asarray(c, np.float64))) % 360.0
def circ_err(a, b):
    d = np.abs(a - b) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)
def trunc(v, m):
    if isinstance(v, dict): return {k: trunc(x, m) for k, x in v.items()}
    return v[:m]

CH = 400
val_cache = {}
def solve_arm(li, cols, lams):
    A = XtX[:, cols][:, :, cols]; Y = Xty[li][:, cols, :]
    return np.stack([np.linalg.solve(A + lam * np.eye(len(cols)), Y) for lam in lams], axis=-1)
log('validation period 2024 ...')
val_sum = {}; val_cnt = {}; val_m0_sum = np.zeros(len(LEADS)); val_m0_cnt = np.zeros(len(LEADS))
for h in ("1-6", "7-12"):
    rec = p._load_pair(2024, h); tmax = len(rec["doy"]) - 720
    idx = np.arange(72, tmax)
    F = p.build_feats(trunc(rec, tmax), 0, "h10")[idx]
    log(f"  2024-{h}: validation rows {len(idx)}")
    for li, L in enumerate(LEADS):
        aL = rec["true"]["mwd"][idx + L]; ok = np.isfinite(aL)
        val_m0_sum[li] += circ_err(p.m0_deg(rec["doy"][idx + L], rec["hour"][idx + L]), aL)[ok].sum(); val_m0_cnt[li] += ok.sum()
        lams = LAMGRID[L]
        if L not in val_cache: val_cache[L] = solve_arm(LEADS.index(L), np.arange(FH), lams)
        Wf = np.ascontiguousarray(val_cache[L].transpose(0, 1, 3, 2)).reshape(n, FH, 2 * len(lams)).astype(np.float32)
        es = np.zeros(len(lams))
        for r0 in range(0, len(idx), CH):
            r1 = min(r0 + CH, len(idx))
            Xc = np.ascontiguousarray(F[r0:r1].transpose(1, 0, 2))
            out = np.matmul(Xc, Wf).reshape(n, r1 - r0, len(lams), 2)
            e = circ_err(deg(out[..., 0], out[..., 1]), aL[r0:r1].T[:, :, None])
            es += np.where(ok[r0:r1].T[:, :, None], e, 0.0).sum(axis=(0, 1))
        val_sum[L] = val_sum.get(L, 0) + es; val_cnt[L] = val_cnt.get(L, 0) + int(ok.sum())
    del F, rec
val_mae = {L: (val_sum[L] / val_cnt[L]).tolist() for L in LEADS}
chosen = {L: int(np.argmin(np.array(val_mae[L]))) for L in LEADS}
log('Validation complete: ' + json.dumps({L: {"lams": LAMGRID[L], "val_mae": [round(x, 4) for x in val_mae[L]], "chosen": LAMGRID[L][chosen[L]], "val_m0": round(float(val_m0_sum[i] / val_m0_cnt[i]), 4)} for i, L in enumerate(LEADS)}, ensure_ascii=False))

meta = {"created": C.now(), "design": "A", "variant": "h10m0f_m0full2001_2023", "leads": LEADS, "n_rows": int(n_rows),
        "sampling": 'per half-year file idx=arange(72,T-720)[::12] (e23 protocol 72, T5a n_rows=13764 alignment); Trainingtarget ≤ 201599 (2023 end); features=file (new M0/EOF)',
        "labels": 'mwd sin/cos at t+L; sqrt(finite) weighting; no intercept column (col5= in features)',
        "overlay": {"file": "h10_m0_cols279_302_by_hour.npy", "sha256": sha(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy")), "columns_0based": [279, 302]},
        "m0_table_sha256": sha(os.path.join(C.NEW, "m0_table.npz")), "eof_basis_sha256": sha(os.path.join(C.NEW, "eof_basis_h10.npz")),
        "moments_file": "R3_moments_h10m0full_sub12.npz", "moments_sha256": moments_sha, "base_cache_signature": ccfg["signature"],
        "lambda_grid": {str(L): LAMGRID[L] for L in LEADS}, "val2024_mae_by_lambda": {str(L): val_mae[L] for L in LEADS},
        "chosen_lambda": {str(L): LAMGRID[L][chosen[L]] for L in LEADS}, "formal_lambda_old": {str(L): FORMAL_LAM[L] for L in LEADS},
        "val2024_m0_mae": {str(L): float(val_m0_sum[i] / val_m0_cnt[i]) for i, L in enumerate(LEADS)}, "val2024_cnt": {str(L): int(val_cnt[L]) for L in LEADS}}
rows = []
for L in LEADS:
    li = LEADS.index(L); lams = LAMGRID[L]
    Wsel = solve_arm(li, np.arange(FH), lams)[:, :, :, chosen[L]].astype(np.float64)
    Wformal = solve_arm(li, np.arange(FH), lams)[:, :, :, lams.index(FORMAL_LAM[L])].astype(np.float64)
    fn = os.path.join(HEADD, f"R3_W_L{L}_h10m0full.npz")
    np.savez_compressed(fn, W=Wsel, W_formal_lambda=Wformal, design=np.array("A"), variant=np.array("h10m0f_m0full2001_2023"), lam=np.array(lams[chosen[L]]),
                        lam_formal_old=np.array(FORMAL_LAM[L]), lead=np.array(L), cols=np.arange(FH), overlay_sha256=np.array(sha(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"))),
                        moments_sha256=np.array(moments_sha), n_rows=np.array(n_rows))
    rows.append({"lead": L, "chosen_lambda": lams[chosen[L]], "formal_lambda_old": FORMAL_LAM[L], "val2024_mae_chosen": round(val_mae[L][chosen[L]], 6),
                 "val2024_mae_formal": round(val_mae[L][lams.index(FORMAL_LAM[L])], 6), "val2024_m0": round(float(val_m0_sum[LEADS.index(L)] / val_m0_cnt[LEADS.index(L)]), 6),
                 "weights_sha256": sha(fn)})
    log(f"L{L}: selected λ={lams[chosen[L]]} (val {val_mae[L][chosen[L]]:.4f}status: {FORMAL_LAM[L]} (val {val_mae[L][lams.index(FORMAL_LAM[L])]:.4f}) M0 {val_m0_sum[LEADS.index(L)]/val_m0_cnt[LEADS.index(L)]:.4f}")

log('6 h ablation arms ...')
arm_rows = []
for arm, cols_arm in ARMS6.items():
    if arm == "full": continue
    cols = np.array(sorted(set(cols_arm))); lams = LAMGRID[6]
    A = XtX[:, cols][:, :, cols]; Y = Xty[LEADS.index(6)][:, cols, :]
    Ws = np.stack([np.linalg.solve(A + lam * np.eye(len(cols)), Y) for lam in lams], axis=-1)
    for h in ("1-6", "7-12"):
        rec = p._load_pair(2024, h); tmax = len(rec["doy"]) - 720; idx = np.arange(72, tmax)
        F = p.build_feats(trunc(rec, tmax), 0, "h10")[idx]
        aL = rec["true"]["mwd"][idx + 6]; ok = np.isfinite(aL)
        Wf = np.ascontiguousarray(Ws.transpose(0, 1, 3, 2)).reshape(n, len(cols), 2 * len(lams)).astype(np.float32)
        es = np.zeros(len(lams))
        for r0 in range(0, len(idx), CH):
            r1 = min(r0 + CH, len(idx))
            Xc = np.ascontiguousarray(F[r0:r1][:, :, cols].transpose(1, 0, 2))
            out = np.matmul(Xc, Wf).reshape(n, r1 - r0, len(lams), 2)
            e = circ_err(deg(out[..., 0], out[..., 1]), aL[r0:r1].T[:, :, None])
            es += np.where(ok[r0:r1].T[:, :, None], e, 0.0).sum(axis=(0, 1))
        val_sum_k = es; break        
    
    es = np.zeros(len(lams)); cnt = 0
    for h in ("1-6", "7-12"):
        rec = p._load_pair(2024, h); tmax = len(rec["doy"]) - 720; idx = np.arange(72, tmax)
        F = p.build_feats(trunc(rec, tmax), 0, "h10")[idx]
        aL = rec["true"]["mwd"][idx + 6]; ok = np.isfinite(aL); cnt += int(ok.sum())
        Wf = np.ascontiguousarray(Ws.transpose(0, 1, 3, 2)).reshape(n, len(cols), 2 * len(lams)).astype(np.float32)
        for r0 in range(0, len(idx), CH):
            r1 = min(r0 + CH, len(idx))
            Xc = np.ascontiguousarray(F[r0:r1][:, :, cols].transpose(1, 0, 2))
            out = np.matmul(Xc, Wf).reshape(n, r1 - r0, len(lams), 2)
            e = circ_err(deg(out[..., 0], out[..., 1]), aL[r0:r1].T[:, :, None])
            es += np.where(ok[r0:r1].T[:, :, None], e, 0.0).sum(axis=(0, 1))
        del F, rec
    k = int(np.argmin(es / cnt))
    Wsel = Ws[:, :, :, k].astype(np.float64)
    fn = os.path.join(HEADD, f"R3_W_L6_{arm}_h10m0full.npz")
    np.savez_compressed(fn, W=Wsel, design=np.array("A"), variant=np.array(f"h10m0f_m0full2001_2023_{arm}"), lam=np.array(lams[k]), lead=np.array(6),
                        cols=cols, gbm_usable_cols=cols, overlay_sha256=np.array(sha(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"))), moments_sha256=np.array(moments_sha))
    arm_rows.append({"arm": arm, "n_cols": int(len(cols)), "chosen_lambda": lams[k], "val2024_mae": round(float(es[k] / cnt), 6), "weights_sha256": sha(fn)})
    log(f"  L6 {arm}: |cols|={len(cols)} λ={lams[k]} val={es[k]/cnt:.4f}")
meta["arms_L6"] = arm_rows
import csv
with open(os.path.join(OUTD, "R3_heads_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
with open(os.path.join(OUTD, "R3_arms_L6.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in arm_rows]
C.atomic_json(meta, os.path.join(OUTD, "R3_heads_meta.json"))
log('Complete')
