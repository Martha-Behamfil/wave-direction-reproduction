# -*- coding: utf-8 -*-
'R4 tail eval.'







import os, sys, io, json, time, gc, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r4_common as C
C.setup_paths()
import numpy as np
import torch
import _tx_common as tx
import r3_train_v2 as T          
from r2_target import decode_deg_np
import r3_eval as E              

OUTD = os.path.join(C.RUNS, "eval4_tail"); os.makedirs(OUTD, exist_ok=True)
SMOKE = os.path.join(C.OUT, "T_smoke"); os.makedirs(SMOKE, exist_ok=True)
T_LO, T_HI = 222656, 223256      
OV = 24                          
EXT_LEN = 223980                 

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def ext_calendar(ctx, upto=EXT_LEN):
    'Ext calendar.'
    ax, Tn = ctx["ax"], ctx["Tn"]
    idx = np.arange(upto)
    dt = np.datetime64("2001-01-01T00:00") + idx.astype("timedelta64[h]")
    day = dt.astype("datetime64[D]")
    jan1 = day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (day - jan1).astype(np.int64) + 1
    hour = (idx % 24).astype(np.int64)
    cal = {"doy": doy.astype(ax["doy"].dtype), "hour": hour.astype(ax["hour"].dtype),
           "CALS": np.sin(2 * np.pi * doy / 365.25).astype(np.float32),
           "CALC": np.cos(2 * np.pi * doy / 365.25).astype(np.float32),
           "HRS": np.sin(2 * np.pi * hour / 24.0).astype(np.float32),
           "HRC": np.cos(2 * np.pi * hour / 24.0).astype(np.float32)}
    chk = {k: bool(np.array_equal(cal[k][:Tn], ax[k])) for k in ("doy", "hour", "CALS", "CALC", "HRS", "HRC")}
    assert all(chk.values()), ('Extended calendar disagrees with the original time axis.', chk)
    log(' day ( axis [0,T) ): ' + json.dumps(chk))
    return cal, chk

def tf_ext(cal, m0n, NG, t, leads):
    'Tf ext.'
    cols = []
    for L in leads:
        srow, crow = m0n.row(cal["doy"][t + L], cal["hour"][t + L])
        cols += [srow.astype(np.float32), crow.astype(np.float32),
                 np.full(NG, cal["CALS"][t + L], np.float32), np.full(NG, cal["CALC"][t + L], np.float32)]
    return np.stack(cols, axis=1).astype(np.float32)

def eval_issues(c, cal, d, rec, issues, amp="", batch=192, tf_check_ax=False):
    'Eval issues.'
    DEV, feat, Tn, PALL, NG, m0n = c["DEV"], c["feat"], c["Tn"], c["PALL"], c["NG"], c["m0n"]
    leads = [int(x) for x in rec["leads"]]; nL = len(leads); Larr = np.array(leads)
    m = tx.build_model(rec["arch"], nL * 4, nL * 2).to(DEV)
    m.load_state_dict(torch.load(os.path.join(C.V2, d, "best.pt"), map_location=DEV, weights_only=True)); m.eval()
    amps = (torch.autocast("cuda", dtype=torch.bfloat16) if amp == "bf16" else None)
    err_sum = np.zeros((len(issues), nL), np.float64); cnt = np.zeros((len(issues), nL), np.int32)
    inp_bad = np.zeros(len(issues), np.int32)
    tfdiff = 0.0; mx = 0.0; t0 = time.time()
    with torch.no_grad():
        for i, t in enumerate(issues):
            H = E.hist_all(c, t); A = E.aux_all(c, t); TF = tf_ext(cal, m0n, NG, t, leads)
            if tf_check_ax and t + max(leads) < Tn:
                tfdiff = max(tfdiff, float(np.abs(TF - E.tf_all(c, t, leads)).max()))
            ok_in = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & np.isfinite(H).all(axis=(1, 2))
            inp_bad[i] = int((~ok_in).sum())
            sc = np.asarray(feat[np.minimum(t + Larr, Tn - 1)][:, :, 0:2])
            lab_ok = np.isfinite(sc).all(axis=2) & ~((sc[..., 0] == 0) & (sc[..., 1] == 0)) & ((t + Larr) < Tn)[:, None]
            true = np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0
            m0 = np.stack([m0n.deg_row(cal["doy"][t + L], cal["hour"][t + L]) for L in leads])
            HT = torch.tensor(np.ascontiguousarray(H[ok_in]), device=DEV)
            AT = torch.tensor(np.ascontiguousarray(A[ok_in]), device=DEV)
            TFT = torch.tensor(np.ascontiguousarray(TF[ok_in]), device=DEV)
            PT = torch.tensor(PALL[ok_in], dtype=torch.long, device=DEV)
            outs = []
            for b0 in range(0, HT.shape[0], batch):
                sl = slice(b0, b0 + batch)
                if amps is None:
                    o = m(HT[sl], AT[sl], PT[sl], TFT[sl])
                else:
                    with amps:
                        o = m(HT[sl], AT[sl], PT[sl], TFT[sl])
                outs.append(o.float())
            o = torch.cat(outs).reshape(-1, nL, 2).double().cpu().numpy()
            ang = np.degrees(np.arctan2(o[..., 0], o[..., 1]))
            degp = (ang % 360.0) if rec["target_mode"] == "direct" else (m0[:, ok_in].T + ang) % 360.0
            e = np.abs(degp - true[:, ok_in].T) % 360.0; e = np.where(e <= 180.0, e, 360.0 - e)
            m_ = lab_ok[:, ok_in].T
            err_sum[i] = np.where(m_, e, 0.0).sum(axis=0); cnt[i] = m_.sum(axis=0)
            if i == 0:
                dn = decode_deg_np(o[:64], m0[:, ok_in][:, :64].T, rec["target_mode"])
                mx = float(np.abs(((degp[:64] - dn + 180.0) % 360.0) - 180.0).max())
    del m; gc.collect(); torch.cuda.empty_cache()
    return {"err_sum": err_sum, "cnt": cnt, "inp_bad": inp_bad, "decode_max": mx,
            "tf_ext_vs_ax_max": tfdiff, "seconds": round(time.time() - t0, 1)}

def smoke(c, cal, chk_cal):
    d = "dlinear__long__s42__r2shared4096_v1_m0full__residual_m0"
    rec = json.load(io.open(os.path.join(C.V2, d, "record.json"), encoding="utf-8"))
    zp = os.path.join(C.E3, d + "__test.npz")
    oj = json.load(io.open(os.path.join(C.E3, d + "__test.json"), encoding="utf-8"))
    orig = np.load(zp)
    oi = orig["issue_idx"]
    assert int(oi[-1]) == T_LO - 1 and len(oi) >= OV, ('The last issue in the source NPZ should be T−721.', int(oi[-1]), len(oi))
    issues = np.arange(T_LO - OV, T_LO)
    amp = oj.get("amp", ""); amp = "" if amp in ("fp32", "", None) else amp
    log(f"overlap replay {d}: issues [{issues[0]},{issues[-1]}] amp={amp!r} original n_issues={oj.get('n_issues')}")
    r = eval_issues(c, cal, d, rec, issues, amp=amp, tf_check_ax=True)
    d_err = float(np.abs(r["err_sum"] - orig["err_sum"][-OV:]).max())
    d_cnt = int(np.abs(r["cnt"] - orig["cnt"][-OV:]).max())
    d_bad = int(np.abs(r["inp_bad"] - orig["input_invalid_grid_count"][-OV:]).max())
    res = {"created": C.now(), "run_dir": d, "overlap_issues": [int(issues[0]), int(issues[-1])], "n_overlap": OV,
           "amp": amp, "orig_best_sha256": oj.get("best_sha256"), "record_best_sha256": (rec.get("checkpoints") or {}).get("best_sha256"),
           "weights_file": "runs/v2/%s/best.pt" % d, "weights_sha256": C.sha256_file(os.path.join(C.V2, d, "best.pt")),
           "ext_calendar_check": chk_cal, "tf_ext_vs_ax_max_abs": r["tf_ext_vs_ax_max"],
           "err_sum_max_abs_diff": d_err, "cnt_max_abs_diff": d_cnt, "inp_bad_max_abs_diff": d_bad,
           "err_sum_exact_equal": bool(d_err == 0.0), "cnt_exact_equal": bool(d_cnt == 0),
           "decode_numpy_vs_torch_max_deg": r["decode_max"], "seconds": r["seconds"],
           "code_sha256": C.sha256_file(os.path.abspath(__file__)),
           "pass": bool(d_cnt == 0 and d_err <= 1e-6 and r["decode_max"] <= 1e-9)}
    C.atomic_json(res, os.path.join(SMOKE, "overlap_check.json"))
    log("SMOKE " + ("PASS" if res["pass"] else "FAIL") + f": d_err={d_err:.3e} d_cnt={d_cnt} d_bad={d_bad} "
        f"tf_ext_vs_ax={r['tf_ext_vs_ax_max']:.3e} decode={r['decode_max']:.1e} {r['seconds']}s")
    return res["pass"]

def batch(c, cal, chk_cal, only=""):
    jobs = [(d_, rec_) for d_, rec_ in E.scan(E.ROOTV2, only) if rec_.get("group") == "long"]
    log(f"long lead run {len(jobs)} items ( skip)")
    done = []
    for d, rec in jobs:
        tag = f"{d}__tail"
        if os.path.exists(os.path.join(OUTD, tag + ".npz")):
            log(f"Already exists. Skipping: {tag}"); done.append(d); continue
        oj = json.load(io.open(os.path.join(C.E3, d + "__test.json"), encoding="utf-8"))
        amp = oj.get("amp", ""); amp = "" if amp in ("fp32", "", None) else amp
        issues = np.arange(T_LO, T_HI)
        r = eval_issues(c, cal, d, rec, issues, amp=amp)
        tot = r["err_sum"].sum(0); n_tot = r["cnt"].sum(0); mae = tot / np.maximum(n_tot, 1)
        np.savez_compressed(os.path.join(OUTD, tag + ".npz"), issue_idx=issues.astype(np.int32),
                            leads=np.array(rec["leads"]), err_sum=r["err_sum"], cnt=r["cnt"],
                            input_invalid_grid_count=r["inp_bad"], amp=amp or "fp32", checkpoint="best",
                            mae_per_lead=mae)
        summ = {"task_key": rec["task_key"], "run_dir": d, "window": "tail", "issue_range": [T_LO, T_HI - 1],
                "n_issues": int(len(issues)), "added_n_per_lead": n_tot.tolist(),
                "tail_mae_per_lead": [round(float(x), 6) for x in mae],
                "expected_added": [600, 552, 480, 360, 180, 0], "leads": rec["leads"],
                "decode_numpy_vs_torch_max_deg": r["decode_max"], "seconds": r["seconds"],
                "best_sha256": (rec.get("checkpoints") or {}).get("best_sha256"),
                "target_mode": rec["target_mode"], "group": rec["group"], "arch": rec["arch"], "seed": rec["seed"],
                "ext_calendar_first_last": {"t_plus_720_of_first": {"idx": T_LO + 720, "doy": int(cal["doy"][T_LO + 720]), "hour": int(cal["hour"][T_LO + 720])},
                                            "t_plus_720_of_last": {"idx": T_HI - 1 + 720, "doy": int(cal["doy"][T_HI - 1 + 720]), "hour": int(cal["hour"][T_HI - 1 + 720])}},
                "ext_calendar_check": chk_cal, "amp": amp or "fp32"}
        C.atomic_json(summ, os.path.join(OUTD, tag + ".json"))
        log(f"✓ {tag} tail values per lead={summ['tail_mae_per_lead']} additional count={n_tot.tolist()} elapsed={r['seconds']}s decoding check={r['decode_max']:.1e}")
        done.append(d)
    C.atomic_json({"created": C.now(), "n_done": len(done), "runs": done,
                   "code_sha256": C.sha256_file(os.path.abspath(__file__))}, os.path.join(OUTD, "tail_batch_done.json"))
    log(f"Batch complete {len(done)}/{len(jobs)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    log('Loading time axis ...'); c = E.setup(); log('Time axis ready')
    cal, chk = ext_calendar(c)
    if a.smoke:
        ok = smoke(c, cal, chk); sys.exit(0 if ok else 2)
    batch(c, cal, chk, a.only)
    log('Tail evaluation ended')

if __name__ == "__main__":
    main()
