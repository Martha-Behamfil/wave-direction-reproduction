# -*- coding: utf-8 -*-
'R3a eval heads.'



import os, sys, io, json, time, csv, gc
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3_common as C
C.setup_paths()
import numpy as np
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
OUTD = os.path.join(C.OUT, "A3_ablation"); os.makedirs(OUTD, exist_ok=True)
LEADS = [6, 12, 24, 48, 72]
FINE = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]; COARSE = [1.0, 5.0, 25.0, 100.0]
LAMGRID = {6: FINE, 12: COARSE, 24: FINE, 48: FINE, 72: COARSE}
R = lambda a, b: list(range(a, b))
CONST = [5]
WIND = R(0, 21) + R(155, 179) + R(195, 211) + [247, 248] + [251, 252] + R(271, 279) + R(319, 335)
WAVE = R(21, 73) + R(73, 105) + [105, 106] + R(107, 155) + R(179, 195) + R(211, 243) + [243, 244, 245, 246] + [249, 250] + R(279, 303) + R(303, 319) + R(335, 347)
INTER = R(253, 271); EOF = R(271, 303); NBH = R(179, 253) + R(303, 335); M0REL = R(279, 303)
ARMS = {"full": R(0, 347), "wind_only": CONST + WIND, "wave_only": CONST + WAVE,
        "wave_only+inter": CONST + WAVE + INTER, "wind_only+inter": CONST + WIND + INTER,
        "noEOF": sorted(set(R(0, 347)) - set(EOF)), "noNeighbourhood": sorted(set(R(0, 347)) - set(NBH)),
        "noM0relative": sorted(set(R(0, 347)) - set(M0REL))}
ARM_ORDER = list(ARMS)
import _tx_common as tx
import r3_train_v2 as T
log('Loading time axis ...'); ax = tx.load_axis(); log('Axis ready')
cache, ccfg = C.get_cache()
coef = np.load(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"), mmap_mode="r")
m0n = T.NewM0(os.path.join(C.NEW, "m0_table.npz"))
p = ax["p"]; p.M0 = dict(np.load(os.path.join(C.NEW, "m0_table.npz"))); p.EOF = dict(np.load(os.path.join(C.NEW, "eof_basis_h10.npz")))
feat = ax["feat"]; n = 563; TE_LO, AXIS_END = 210384, 223376; CTX = 168
def deg(s, c): return np.degrees(np.arctan2(np.asarray(s, np.float64), np.asarray(c, np.float64))) % 360.0
def circ_err(a, b):
    d = np.abs(a - b) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)
def trunc(v, m):
    if isinstance(v, dict): return {k: trunc(x, m) for k, x in v.items()}
    return v[:m]
mom = np.load(os.path.join(C.RUNS, "heads", "R3_moments_h10m0full_sub12.npz"))
XtX, Xty = mom["XtX"], mom["Xty"]
def solve_arm(li, cols, lams):
    A = XtX[:, cols][:, :, cols]; Y = Xty[li][:, cols, :]
    return np.stack([np.linalg.solve(A + lam * np.eye(len(cols)), Y) for lam in lams], axis=-1)

log('validation period 2024 ...')
val_sum = {(a, L): np.zeros(len(LAMGRID[L])) for a in ARMS for L in LEADS}
val_cnt = {(a, L): 0 for a in ARMS for L in LEADS}
val_m0_sum = np.zeros(len(LEADS)); val_m0_cnt = np.zeros(len(LEADS))
CH = 400
def feats_rows_file(rec, idx, CTXW=168, step=None):
    'Feats rows file.'
    out = np.empty((len(idx), 563, 347), np.float32)
    tmax_f = len(rec["doy"])
    for k in range(0, len(idx), step or CH):
        c0, c1 = idx[k], idx[min(k + (step or CH), len(idx)) - 1] + 1
        w0 = 0 if c0 < CTXW else c0 - CTXW
        sub = {kk: (vv[w0:c1] if not isinstance(vv, dict) else {k3: v3[w0:c1] for k3, v3 in vv.items()}) for kk, vv in rec.items()}
        F = p.build_feats(sub, 0, "h10")
        out[k:k + (min(k + (step or CH), len(idx)) - k)] = F[c0 - w0:c1 - w0]
    return out
for h in ("1-6", "7-12"):
    rec = p._load_pair(2024, h); tmax = len(rec["doy"]) - 720
    idx = np.arange(72, tmax)
    F = feats_rows_file(rec, idx)
    log(f"  2024-{h}: validation rows {len(idx)}")
    for li, L in enumerate(LEADS):
        aL = rec["true"]["mwd"][idx + L]; ok = np.isfinite(aL)
        val_m0_sum[li] += circ_err(p.m0_deg(rec["doy"][idx + L], rec["hour"][idx + L]), aL)[ok].sum(); val_m0_cnt[li] += ok.sum()
        lams = LAMGRID[L]
        for arm in ARMS:
            cols = np.array(sorted(set(ARMS[arm]) & set(range(347))))
            Ws = solve_arm(LEADS.index(L), cols, lams)
            Wf = np.ascontiguousarray(Ws.transpose(0, 1, 3, 2)).reshape(n, len(cols), 2 * len(lams)).astype(np.float32)
            es = np.zeros(len(lams))
            for r0 in range(0, len(idx), CH):
                r1 = min(r0 + CH, len(idx))
                Xc = np.ascontiguousarray(F[r0:r1][:, :, cols].transpose(1, 0, 2))
                out = np.matmul(Xc, Wf).reshape(n, r1 - r0, len(lams), 2)
                e = circ_err(deg(out[..., 0], out[..., 1]), aL[r0:r1].T[:, :, None])
                es += np.where(ok[r0:r1].T[:, :, None], e, 0.0).sum(axis=(0, 1))
            val_sum[(arm, L)] += es; val_cnt[(arm, L)] += int(ok.sum())
    del F, rec; gc.collect()
val_mae = {k: (val_sum[k] / val_cnt[k]).tolist() for k in val_sum}
chosen = {k: int(np.argmin(np.array(val_mae[k]))) for k in val_mae}
json.dump({"val_mae": {json.dumps(list(k)): v for k, v in val_mae.items()}, "chosen": {json.dumps(list(k)): LAMGRID[k[1]][v] for k, v in chosen.items()},
           "val_m0": {str(L): float(val_m0_sum[i] / val_m0_cnt[i]) for i, L in enumerate(LEADS)}},
          open(os.path.join(OUTD, "R3_val2024_mae.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log('Validation complete; selected λ: ' + json.dumps({f"{a}/L{L}": LAMGRID[L][chosen[(a, L)]] for a in ARM_ORDER for L in LEADS}, ensure_ascii=False)[:400])

rows = []
for li, L in enumerate(LEADS):
    iss = np.arange(TE_LO, AXIS_END - L)
    err_sum = np.zeros((len(iss), len(ARM_ORDER))); n_by = np.zeros((len(iss), len(ARM_ORDER)), np.int64)
    m0_sum = np.zeros(len(iss)); m0_n = np.zeros(len(iss), np.int64)
    colsL = [np.array(sorted(set(ARMS[a]) & set(range(347)))) for a in ARM_ORDER]
    Wsel = []
    for ai, a in enumerate(ARM_ORDER):
        lams = LAMGRID[L]
        Wsel.append(solve_arm(li, colsL[ai], lams)[:, :, :, chosen[(a, L)]].astype(np.float32))
    PALL = np.arange(n)
    for a0 in range(0, len(iss), 300):
        a1 = min(a0 + 300, len(iss))
        F = np.empty((a1 - a0, n, 347), np.float32)
        for i, t in enumerate(iss[a0:a1]):
            Fi = cache.gather(np.full(n, int(t)), PALL)
            Fi[:, T.SLOT] = coef[t]
            F[i] = Fi
        trows = iss[a0:a1] + L
        ts = np.array(feat[trows, :, 0]); tc = np.array(feat[trows, :, 1])
        truth = deg(np.nan_to_num(ts, 0), np.nan_to_num(tc, 0))
        ok = np.isfinite(ts) & np.isfinite(tc) & ~((ts == 0) & (tc == 0))
        m0t = m0n.deg(np.repeat(ax["doy"][trows], 1), np.repeat(ax["hour"][trows], 1), PALL) if False else np.stack([m0n.deg(np.full(n, ax["doy"][r]), np.full(n, ax["hour"][r]), PALL) for r in trows])
        m0_sum[a0:a1] += np.where(ok, circ_err(m0t, truth), 0).sum(axis=1); m0_n[a0:a1] += ok.sum(axis=1)
        for ai in range(len(ARM_ORDER)):
            Xc = np.ascontiguousarray(F[:, :, colsL[ai]].transpose(1, 0, 2))
            out = np.matmul(Xc, Wsel[ai])
            pd = deg(out[..., 0], out[..., 1]).T
            err_sum[a0:a1, ai] += np.where(ok, circ_err(pd, truth), 0).sum(axis=1); n_by[a0:a1, ai] += ok.sum(axis=1)
        del F
    np.savez_compressed(os.path.join(OUTD, f"R3_test_perissue_L{L}.npz"), issue_idx=iss.astype(np.int32), arms=np.array(ARM_ORDER),
                        err_sum_by_issue_by_arm=err_sum, n_by_issue_by_arm=n_by, m0full_err_sum_by_issue=m0_sum, m0full_n_by_issue=m0_n,
                        chosen_lambda_by_arm={a: LAMGRID[L][chosen[(a, L)]] for a in ARM_ORDER})
    tm = {a: float(err_sum[:, ai].sum() / n_by[:, ai].sum()) for ai, a in enumerate(ARM_ORDER)}
    rows.append({"lead": L, **{a: round(tm[a], 6) for a in ARM_ORDER}, "M0full": round(float(m0_sum.sum() / m0_n.sum()), 6),
                 "n_pairs": int(n_by[:, 0].sum()), "lambda": {a: LAMGRID[L][chosen[(a, L)]] for a in ARM_ORDER}})
    log(f"L{L}: full={tm['full']:.4f} M0(new)={m0_sum.sum()/m0_n.sum():.4f} n={int(n_by[:,0].sum()):,}")
with open(os.path.join(OUTD, "R3_abl_test_exact.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
md = [f"# A3 · updatedweights key (generate {C.now()})", "", 'Testwindow = leads window( T5b );λ per 2024 selected;M0 = 2001–2023 training periodnewtable.', "",
      '| leads | ' + " | ".join(ARM_ORDER) + ' | M0(new) | n_pairs |', "|---|" + "---|" * (len(ARM_ORDER) + 2)]
for r in rows:
    md.append(f"| {r['lead']} | " + " | ".join(f"{r[a]:.4f}" for a in ARM_ORDER) + f" | {r['M0full']:.4f} | {r['n_pairs']:,} |")
io.open(os.path.join(OUTD, "R3_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
