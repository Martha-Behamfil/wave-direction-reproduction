# -*- coding: utf-8 -*-
'T1b ar24 two conventions.'











import sys, os, json, time, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

ROOT = 'local_inputs/P017/lunwen_xiugai'
OUT = os.path.join(ROOT, '_second_revision_R2_20261201', 'T1_short_lead_comparison')
os.chdir(ROOT)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

LEADS = [int(x) for x in os.environ.get("T1B_LEADS", "1,3,6,12,24,48,72").split(",")]     
TAGS = os.environ.get("T1B_TAG", "")                                                   
TR_TARGET_MAX = 201599
VAL_LO, VAL_HI = 201600, 210383
TE_LO, AXIS_END = 210384, 223376
LAMBDAS = [0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]
N_GRID, DIM = 563, 49
PEN = {"col0": np.r_[0.0, np.ones(48)], "intercept": np.r_[np.ones(48), 0.0]}   
lag0s = [int(a) for a in sys.argv[1:]] or [0, 1]

sc = np.asarray(np.load("e2_data/feat.npy", mmap_mode="r")[:, :, 0:2], dtype=np.float32)
valid = np.isfinite(sc).all(axis=2)
log(f"axis {sc.shape} valid {valid.mean():.6f}")

def deg(s, c): return np.degrees(np.arctan2(np.asarray(s, dtype=np.float64), np.asarray(c, dtype=np.float64))) % 360.0
def circ_err(p, a):
    d = np.abs(p - a) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)

def lag_mat(issues, lag0):
    'Lag mat.'
    X = np.empty((N_GRID, len(issues), 48), dtype=np.float64)
    for k in range(24):
        rows = issues - (lag0 + k)
        X[:, :, 2 * k] = sc[rows, :, 0].T
        X[:, :, 2 * k + 1] = sc[rows, :, 1].T
    return X

def aug(Xg):
    out = np.empty((Xg.shape[0], DIM), dtype=np.float64)
    out[:, :48] = Xg; out[:, 48] = 1.0
    return out

results = {}
for lag0 in lag0s:
    for L in LEADS:
        fjson = os.path.join(OUT, f"T1b_ar24_L{L}_lag0{lag0}{TAGS}.json")
        if os.path.exists(fjson):
            results[f"lag0={lag0},L={L}"] = json.load(open(fjson, encoding="utf-8"))
            log(f"skip(already exists) lag0={lag0} L{L}"); continue
        issues = np.arange(TE_LO, AXIS_END - L)
        tr_issues = np.arange(168, TR_TARGET_MAX - L + 1)
        va_issues = np.arange(VAL_LO, VAL_HI - L + 1)
        log(f"\n== lag0={lag0} L{L}: Testissue{len(issues)} Training{len(tr_issues)} Validation{len(va_issues)}")
        
        XtX = np.zeros((N_GRID, DIM, DIM)); XtY = np.zeros((N_GRID, DIM, 2))
        CH = 1000
        for a in range(0, len(tr_issues), CH):
            blk = tr_issues[a:a + CH]
            Xb = lag_mat(blk, lag0)
            vok = np.ascontiguousarray(valid[blk + L].T)
            ts = np.ascontiguousarray(sc[blk + L, :, 0].astype(np.float64).T)
            tc = np.ascontiguousarray(sc[blk + L, :, 1].astype(np.float64).T)
            for g in range(N_GRID):
                wg = vok[g]
                if not wg.any(): continue
                xg = aug(Xb[g][wg])
                XtX[g] += xg.T @ xg
                XtY[g] += xg.T @ np.column_stack([ts[g][wg], tc[g][wg]])
            del Xb, vok, ts, tc
        log(f" TrainingComplete")
        
        Xva = lag_mat(va_issues, lag0)
        td_va = np.ascontiguousarray(deg(sc[va_issues + L, :, 0], sc[va_issues + L, :, 1]).T)
        vok_va = np.ascontiguousarray(valid[va_issues + L].T)
        rec = {}
        for mode in ("col0", "intercept"):
            Dpen = PEN[mode]
            best_lam, best_mae, lam_record = None, 1e18, {}
            for lam in LAMBDAS:
                W = np.linalg.solve(XtX + lam * np.diag(Dpen)[None], XtY)
                errs = []
                for g in range(N_GRID):
                    mg = vok_va[g]
                    if not mg.any(): continue
                    pr = aug(Xva[g][mg]) @ W[g]
                    errs.append(circ_err(deg(pr[:, 0], pr[:, 1]), td_va[g][mg]))
                mae = float(np.concatenate(errs).mean()) if errs else 0.0
                lam_record[lam] = round(mae, 6)
                if mae < best_mae: best_mae, best_lam = mae, lam
            Wfin = np.linalg.solve(XtX + best_lam * np.diag(Dpen)[None], XtY)
            
            n_i = len(issues)
            ar_tot = np.zeros(n_i); pers_tot = np.zeros(n_i); n_by = np.zeros(n_i, dtype=np.int32)
            for a in range(0, n_i, CH):
                blk = issues[a:a + CH]
                Xb = lag_mat(blk, lag0)
                td = np.ascontiguousarray(deg(sc[blk + L, :, 0], sc[blk + L, :, 1]).T)
                pp = np.ascontiguousarray(deg(sc[blk, :, 0], sc[blk, :, 1]).T)
                vok = np.ascontiguousarray(valid[blk + L].T)
                for g in range(N_GRID):
                    mg = vok[g]
                    if not mg.any(): continue
                    idx = np.where(mg)[0]
                    pr = aug(Xb[g][mg]) @ Wfin[g]
                    ar_tot[a + idx] += circ_err(deg(pr[:, 0], pr[:, 1]), td[g][mg])
                    pers_tot[a + idx] += circ_err(pp[g][mg], td[g][mg])
                n_by[a:a + len(blk)] = vok.sum(axis=0)
                del Xb, td, pp, vok
            mae_ar = float(ar_tot.sum() / n_by.sum()); mae_p = float(pers_tot.sum() / n_by.sum())
            log(f"  [{mode:9s}] λ={best_lam} Validation={best_mae:.4f} → AR24={mae_ar:.4f}° Persistence(t)={mae_p:.4f}° n={int(n_by.sum()):,}")
            np.savez_compressed(os.path.join(OUT, f"T1b_ar24_L{L}_lag0{lag0}_{mode}{TAGS}.npz"),
                                issue_idx=issues.astype(np.int32), n_by_issue=n_by,
                                ar24_error_total=ar_tot, persistence_t_error_total=pers_tot, W=Wfin)
            rec[mode] = {"ar24_mae": round(mae_ar, 6), "persistence_t_mae": round(mae_p, 6),
                         "best_lambda": best_lam, "lambda_val_mae": lam_record, "val_mae": round(best_mae, 6),
                         "n": int(n_by.sum()), "weights_sha256": hashlib.sha256(Wfin.tobytes()).hexdigest()}
            del Wfin
        del XtX, XtY, Xva
        results[f"lag0={lag0},L={L}"] = {
            "lag0": lag0, "latest_input_row_offset_from_issue": -lag0, "oldest_input_row_offset": -(lag0 + 23),
            "lead": L, "n_issues": int(len(issues)),
            "train_issues": [int(tr_issues[0]), int(tr_issues[-1])], "val_issues": [int(va_issues[0]), int(va_issues[-1])],
            "test_issues": [int(issues[0]), int(issues[-1])], "variants": rec}
        json.dump(results[f"lag0={lag0},L={L}"], open(fjson, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

log('\n===== summary (AR24 MAE, °) =====')
for L in LEADS:
    r0 = results.get(f"lag0=0,L={L}"); r1 = results.get(f"lag0=1,L={L}")
    f = lambda r, m: f"{r['variants'][m]['ar24_mae']:.4f}" if r else "-"
    p = f"{(r0 or r1)['variants']['col0']['persistence_t_mae']:.4f}" if (r0 or r1) else "-"
    print(f"  L{L:>5} | lag0=0 intercept={f(r0,'intercept')} col0={f(r0,'col0')} | lag0=1 col0={f(r1,'col0')} intercept={f(r1,'intercept')} | Persistence(t)={p}")
if not TAGS:
    print(' table7(a) AR(24): 0.68 2.47 5.19 9.63 15.91 25.08 29.28 | Persistence: 1.19 3.39 6.27 10.74 16.91 26.36 31.26')
    print('reference workstation classical_v7 AR(24, lag1-24): 1.5452 3.4065 6.0304 10.2524 16.3969 25.3381 29.3851')
else:
    print(' table7(b) AR(24)(=reference workstation classical_baselines_long_v1, lag1-24): 31.42 32.60 34.55 35.67 38.95 41.86 44.21')
