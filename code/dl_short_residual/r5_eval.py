# -*- coding: utf-8 -*-
'R5 eval.'









import os, sys, io, json, time, glob, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r5_common as C
C.setup_paths()
import numpy as np
import torch
import _tx_common as tx
from r5_train import build_val_pack, anchor_deg_np, valid_direction_np

OUTD = os.path.join(C.RUNS, "eval5"); os.makedirs(OUTD, exist_ok=True)
REF = np.load(os.path.join(C.EXTRACTED, 'test_keys_and_valid_counts_by_lead.npz'), allow_pickle=False)
TE_LO, TN = 210384, 223376
LEADS_M = [1, 3, 6, 12, 24, 48, 72]
SEL = [1, 3, 6]
EXT_LEN = TN + 730
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def circ(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) % 360.0
    return np.where(d <= 180.0, d, 360.0 - d)

def ext_tables(ax):
    'Ext tables.'
    idx = np.arange(EXT_LEN)
    dt = np.datetime64("2001-01-01T00:00") + idx.astype("timedelta64[h]")
    day = dt.astype("datetime64[D]")
    jan1 = day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = ((day - jan1).astype(np.int64) + 1).astype(ax["doy"].dtype)
    hour = (idx % 24).astype(ax["hour"].dtype)
    CALS = np.sin(2 * np.pi * doy.astype(np.float64) / 365.25).astype(np.float32)
    CALC = np.cos(2 * np.pi * doy.astype(np.float64) / 365.25).astype(np.float32)
    HRS = np.sin(2 * np.pi * hour.astype(np.float64) / 24.0).astype(np.float32)
    HRC = np.cos(2 * np.pi * hour.astype(np.float64) / 24.0).astype(np.float32)
    chk = {k: bool(np.array_equal(v[:TN], ax[k])) for k, v in (("doy", doy), ("hour", hour), ("CALS", CALS), ("CALC", CALC), ("HRS", HRS), ("HRC", HRC))}
    assert all(chk.values()), ('Extended calendar disagrees with the original time axis.', chk)
    m0_ext = ax["p"].m0_deg(doy[TN:], hour[TN:])                      # (EXT_LEN−TN, 563)
    m0_chk = ax["p"].m0_deg(doy[TN - 24:TN], hour[TN - 24:TN])
    ang_ax = np.degrees(np.arctan2(ax["M0S"][TN - 24:TN, 0].astype(np.float64), ax["M0C"][TN - 24:TN, 0].astype(np.float64))) % 360.0
    ang_chk = np.degrees(np.arctan2(np.sin(np.deg2rad(m0_chk[:, 0])), np.cos(np.deg2rad(m0_chk[:, 0])))) % 360.0
    m0_diff = float(np.abs(((ang_chk - ang_ax + 180) % 360) - 180).max())
    M0S = np.concatenate([ax["M0S"], np.sin(np.deg2rad(m0_ext)).astype(np.float32)], axis=0)
    M0C = np.concatenate([ax["M0C"], np.cos(np.deg2rad(m0_ext)).astype(np.float32)], axis=0)
    log(f" table : day ; M0 vs axis (end24 , grid point0) maximum ={m0_diff:.2e}")
    return {"doy": doy, "hour": hour, "CALS": CALS, "CALC": CALC, "M0S": M0S, "M0C": M0C, "m0_ext_diff": m0_diff}

def hist_all(ax, mean, std, t):
    feat, NG = ax["feat"], ax["n"]
    idx = np.arange(t - 168, t); H = np.zeros((NG, 168, 12), np.float32)
    for ci in range(8):
        H[:, :, ci] = np.nan_to_num((feat[idx, :, ci].T - mean[ci]) / std[ci], 0.0)
    H[:, :, 8] = ax["CALS"][idx][None, :]; H[:, :, 9] = ax["CALC"][idx][None, :]
    H[:, :, 10] = ax["HRS"][idx][None, :]; H[:, :, 11] = ax["HRC"][idx][None, :]
    return H

def tf_all(ext, t):
    E = ext; NG = 563; cols = []
    for L in LEADS_M:
        cols += [E["M0S"][t + L], E["M0C"][t + L], np.full(NG, E["CALS"][t + L], np.float32), np.full(NG, E["CALC"][t + L], np.float32)]
    return np.stack(cols, axis=1).astype(np.float32)

def lag0_feats(feat, t, p):
    'Lag0 feats.'
    X = np.empty((len(t), 49), np.float64)
    for k in range(24):
        sc = np.asarray(feat[t - k, p, 0:2], np.float64)
        X[:, 2 * k] = sc[:, 0]; X[:, 2 * k + 1] = sc[:, 1]
    X[:, 48] = 1.0
    return X

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default="")
    a = ap.parse_args()
    log('Loading time axis ...'); ax = tx.load_axis(); log('Time axis ready')
    cache, _ = C.get_cache()
    mean, std = tx.channel_stats(ax)
    _, aux_chunked = tx.make_build_aux(ax)
    ext = ext_tables(ax)
    pack = build_val_pack(ax, "short", aux_chunked, cache, "chunked", log)
    feat, NG, PALL = ax["feat"], ax["n"], np.arange(563)
    DEV = "cuda" if os.environ.get("PAPER_DEVICE") != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    
    for L in SEL:
        ri = REF[f"L{L}_issue_idx"]
        assert int(ri[0]) == TE_LO and int(ri[-1]) == TN - 1 - L and len(ri) == TN - 1 - L - TE_LO + 1, (L, len(ri), int(ri[-1]))
    log('Issue-time alignment passed at L1/L3/L6 = ' + "/".join(str(len(REF[f'L{L}_issue_idx'])) for L in SEL))
    
    AR = {L: np.load(os.path.join(C.T1DIR, f"T1b_ar24_L{L}_lag00_intercept.npz"), allow_pickle=False) for L in SEL}
    
    vt, vp = pack["issue_idx"], pack["grid_id"]
    v_anchor = pack["anchor_deg"].numpy()
    v_true = pack["true_deg"].numpy()
    ref24 = {"persistence": {}, "ar24": {}}
    for li, L in enumerate(SEL):
        pe = circ(v_anchor, v_true[:, pack["leads"].index(L)])
        ref24["persistence"][L] = float(pe.mean())
        X = lag0_feats(feat, vt, vp)
        pr = np.stack([np.einsum('nf,nf->n', X, AR[L]["W"][vp, :, 0]),
                       np.einsum('nf,nf->n', X, AR[L]["W"][vp, :, 1])], axis=-1)
        ar_deg = np.degrees(np.arctan2(pr[..., 0], pr[..., 1])) % 360.0
        ref24["ar24"][L] = float(circ(ar_deg, v_true[:, pack["leads"].index(L)]).mean())
    log('2024 keyreference: Persistence ' + " ".join(f"L{L}={ref24['persistence'][L]:.3f}" for L in SEL)
        + " | AR24 " + " ".join(f"L{L}={ref24['ar24'][L]:.3f}" for L in SEL))
    
    master = np.arange(TE_LO, TN - 1)                     
    runs = []
    for rd in sorted(os.listdir(os.path.join(C.RUNS, "formal"))):
        rf = os.path.join(C.RUNS, "formal", rd, "record.json")
        if rd.endswith("__smoke") or not os.path.exists(rf):
            continue
        try:
            rec = json.load(io.open(rf, encoding="utf-8"))
        except Exception:
            continue
        if rec.get("status") != "done" or not rec.get("reload_check_pass"):
            continue
        if a.only and a.only not in rec["task_key"]:
            continue
        runs.append((rd, rec))
    log(f" status: {len(runs)} items")
    summary = []
    for rd, rec in runs:
        t0 = time.time()
        out_npz = os.path.join(OUTD, rd + "__test.npz")
        if os.path.exists(out_npz):
            log(f"Already exists. Skipping: {rd}")
            summary.append(json.load(io.open(out_npz.replace(".npz", ".json"), encoding="utf-8")))
            continue
        m = tx.build_model(rec["arch"], 28, 14).to(DEV)
        m.load_state_dict(torch.load(os.path.join(rec["output_dir"], "best.pt"), map_location=DEV, weights_only=True)); m.eval()
        per = {L: {"idx": [], "n": [], "e": []} for L in SEL}
        per_pers = {L: {"e": []} for L in SEL}
        with torch.no_grad():
            for i, t in enumerate(master):
                H = hist_all(ax, mean, std, int(t))
                A = np.concatenate([cache.gather(np.full(NG, int(t)), PALL),
                                    np.broadcast_to(ax["SLOW11"][int(t)], (NG, ax["SLOW11"].shape[1]))], axis=1).astype(np.float32)
                TF = tf_all(ext, int(t))
                ok_in = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & np.isfinite(H).all(axis=(1, 2))
                anc = feat[int(t), :, 0:2].astype(np.float64)
                ok_a = valid_direction_np(anc)
                o = m(torch.tensor(np.ascontiguousarray(H[ok_in]), device=DEV), torch.tensor(np.ascontiguousarray(A[ok_in]), device=DEV),
                      torch.tensor(PALL[ok_in], dtype=torch.long, device=DEV), torch.tensor(np.ascontiguousarray(TF[ok_in]), device=DEV))
                o = o.reshape(-1, 7, 2).double().cpu().numpy()
                ang = np.degrees(np.arctan2(o[..., 0], o[..., 1]))
                anc_deg = np.degrees(np.arctan2(anc[ok_in, 0], anc[ok_in, 1]))
                for L in SEL:
                    if t > TN - 1 - L:
                        continue
                    lab = feat[int(t) + L, :, 0:2].astype(np.float64)
                    ok_l = valid_direction_np(lab)
                    msk = ok_l[ok_in]
                    deg = (anc_deg + ang[:, LEADS_M.index(L)]) % 360.0
                    true_deg = np.degrees(np.arctan2(lab[ok_in, 0], lab[ok_in, 1])) % 360.0
                    e = circ(deg[msk], true_deg[msk])
                    pe = circ(anc_deg[msk], true_deg[msk])
                    per[L]["idx"].append(int(t)); per[L]["n"].append(int(msk.sum())); per[L]["e"].append(float(e.sum()))
                    per_pers[L]["e"].append(float(pe.sum()))
        
        align = {}
        for L in SEL:
            idx = np.array(per[L]["idx"], np.int64); n = np.array(per[L]["n"], np.int32)
            e = np.array(per[L]["e"], np.float64)
            ri, rn = REF[f"L{L}_issue_idx"], REF[f"L{L}_n_by_issue"]
            ie = np.array_equal(idx, ri); ne = np.array_equal(n, rn.astype(np.int32))
            if not (ie and ne):
                bad = np.where((idx != ri) | (n != rn.astype(np.int32)))[0] if idx.shape == ri.shape else None
                fail = {"issue_axis_equal": bool(ie), "n_equal": bool(ne),
                        "n_mismatch_indices": (bad[:20].tolist() if bad is not None else 'Shapes do not match'),
                        "n_mine_at": (n[bad[:20]].tolist() if bad is not None else None),
                        "n_ref_at": (rn[bad[:20]].tolist() if bad is not None else None)}
                C.atomic_json({"run": rd, "lead": L, "failure": fail}, os.path.join(OUTD, f"{rd}__ALIGN_FAIL_L{L}.json"))
                raise SystemExit(f"alignment with the reference failed {rd} L{L}: {fail}")
            align[L] = True
            assert (e >= 0).all() and (e <= 180.0 * n + 1e-7).all()
        res = {f"L{L}_issue_idx": np.array(per[L]["idx"], np.int64) for L in SEL}
        res.update({f"L{L}_n_by_issue": np.array(per[L]["n"], np.int32) for L in SEL})
        res.update({f"L{L}_error_total": np.array(per[L]["e"], np.float64) for L in SEL})
        q = out_npz + ".part"
        with open(q, "wb") as f:
            np.savez_compressed(f, **res)
        os.replace(q, out_npz)
        mae = {L: float(np.array(per[L]["e"]).sum() / np.array(per[L]["n"]).sum()) for L in SEL}
        pmae = {L: float(np.array(per_pers[L]["e"]).sum() / np.array(per[L]["n"]).sum()) for L in SEL}
        armae = {L: float(AR[L]["ar24_error_total"].sum() / AR[L]["n_by_issue"].sum()) for L in SEL}
        arper = {L: float(AR[L]["persistence_t_error_total"].sum() / AR[L]["n_by_issue"].sum()) for L in SEL}
        
        m2 = tx.build_model(rec["arch"], 28, 14).to(DEV)
        m2.load_state_dict(torch.load(os.path.join(rec["output_dir"], "best.pt"), map_location=DEV, weights_only=True)); m2.eval()
        err_sum = np.zeros(7); cnt = 0
        with torch.no_grad():
            for i in range(0, pack["n_valid"], 128):
                sl = slice(i, min(i + 128, pack["n_valid"]))
                o = m2(pack["H"][sl].to(DEV), pack["A"][sl].to(DEV), pack["pt"][sl].to(DEV), pack["TF"][sl].to(DEV))
                o3 = o.reshape(o.shape[0], 7, 2).double().cpu().numpy()
                deg = (pack["anchor_deg"][sl].numpy()[:, None] + np.degrees(np.arctan2(o3[..., 0], o3[..., 1]))) % 360.0
                err_sum += np.abs((deg - pack["true_deg"][sl].numpy() + 180) % 360 - 180).sum(0); cnt += deg.shape[0]
        v_mae = err_sum / cnt
        v_score = float(np.mean([v_mae[pack["leads"].index(L)] for L in SEL]))
        reload_diff = abs(v_score - rec["best_score"])
        summ = {"run_dir": rd, "task_key": rec["task_key"], "arch": rec["arch"], "seed": rec["seed"],
                "test_mae": {str(L): round(mae[L], 4) for L in SEL},
                "test_persistence_mae": {str(L): round(pmae[L], 4) for L in SEL},
                "test_ar24_mae": {str(L): round(armae[L], 4) for L in SEL},
                "test_ar24_persistence_mae": {str(L): round(arper[L], 4) for L in SEL},
                "n_pairs": {str(L): int(np.array(per[L]["n"]).sum()) for L in SEL},
                "val2024_mae_sel3_of_this_ckpt": [round(float(x), 6) for x in [v_mae[pack["leads"].index(L)] for L in SEL]],
                "reload_score_this_process": round(v_score, 6), "reload_vs_record_diff": round(reload_diff, 12),
                "reload_pass_le1e_4": bool(reload_diff <= 1e-4), "seconds": round(time.time() - t0, 1),
                "align_with_reference_all_pass": True}
        C.atomic_json(summ, out_npz.replace(".npz", ".json"))
        log(f"✓ {rd}: Test leads=" + "/".join(f"{mae[L]:.3f}" for L in SEL)
            + f" Persistence={pmae[1]:.3f}/{pmae[3]:.3f}/{pmae[6]:.3f} AR24={armae[1]:.3f}/{armae[3]:.3f}/{armae[6]:.3f}"
            + f" Reload difference={reload_diff:.1e} {summ['seconds']}s")
        del m, m2
        import gc; gc.collect(); torch.cuda.empty_cache()
        summary.append(summ)
    
    out = {"created": C.now(), "ref2024": ref24, "runs": summary,
           "code_sha256": C.sha256_file(os.path.abspath(__file__)),
           "ext_m0_check_diff": ext["m0_ext_diff"]}
    C.atomic_json(out, os.path.join(C.OUT, "R5_eval_summary.json"))
    md = [f"# R5 · items summary(generate {C.now()};Test = 2025+ leadsfull window, axis keyalignment )", "",
          f"2024 keyreference(4,096 key):Persistence " + "/".join(f"{ref24['persistence'][L]:.3f}" for L in SEL)
          + ";AR(24) " + "/".join(f"{ref24['ar24'][L]:.3f}" for L in SEL), "",
          '| run | Test 1/3/6 h | windowPersistence | window AR(24) | 2024 leads(reload) | Reload difference |', "|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['arch']} s{s['seed']} | " + "/".join(f"{s['test_mae'][str(L)]:.2f}" for L in SEL)
                  + " | " + "/".join(f"{s['test_persistence_mae'][str(L)]:.2f}" for L in SEL)
                  + " | " + "/".join(f"{s['test_ar24_mae'][str(L)]:.2f}" for L in SEL)
                  + " | " + "/".join(f"{v:.2f}" for v in s["val2024_mae_sel3_of_this_ckpt"])
                  + f" | {s['reload_vs_record_diff']:.1e} |")
    io.open(os.path.join(C.OUT, "R5_eval_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
