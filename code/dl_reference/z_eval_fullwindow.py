# -*- coding: utf-8 -*-
'Z eval fullwindow.'










import os, sys, io, json, time, gc, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2b_common as C
C.setup_paths()
import numpy as np
import torch
import r2_train_v2 as T
from r2_target import decode_deg_np

OUTD = os.path.join(C.RUNS, "eval"); os.makedirs(OUTD, exist_ok=True)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def setup():
    log('Loading time axis ...'); ax = T.tx.load_axis(); log('Time axis ready')
    cache, _ = C.get_cache()
    mean, std = T.tx.channel_stats(ax); _, aux_chunked = T.tx.make_build_aux(ax)
    ctx = {"ax": ax, "cache": cache, "feat": ax["feat"], "NG": int(ax["n"]), "ctxN": int(T.tx.CTX), "mean": mean, "std": std,
           "aux_chunked": aux_chunked, "TE_LO": int(ax["te_lo"]), "Tn": int(ax["T"]), "VA_LO": 201600, "VA_HI": 210383,
           "PALL": np.arange(int(ax["n"])), "DEV": "cuda" if torch.cuda.is_available() else "cpu"}
    return ctx
def hist_all(c, t):
    feat, NG, ctxN, ax, mean, std = c["feat"], c["NG"], c["ctxN"], c["ax"], c["mean"], c["std"]
    idx = np.arange(t - ctxN, t); H = np.zeros((NG, ctxN, 12), np.float32)
    for ci in range(8):
        H[:, :, ci] = np.nan_to_num((feat[idx, :, ci].T - mean[ci]) / std[ci], 0.0)
    H[:, :, 8] = ax["CALS"][idx][None, :]; H[:, :, 9] = ax["CALC"][idx][None, :]
    H[:, :, 10] = ax["HRS"][idx][None, :]; H[:, :, 11] = ax["HRC"][idx][None, :]
    return H
def aux_all(c, t):                                   
    S = c["ax"]["SLOW11"]
    return np.concatenate([c["cache"].gather(np.full(c["NG"], t), c["PALL"]), np.broadcast_to(S[t], (c["NG"], S.shape[1]))], axis=1).astype(np.float32)
def tf_all(c, t, leads):
    ax, NG = c["ax"], c["NG"]; cols = []
    for L in leads: cols += [ax["M0S"][t + L], ax["M0C"][t + L], np.full(NG, ax["CALS"][t + L], np.float32), np.full(NG, ax["CALC"][t + L], np.float32)]
    return np.stack(cols, axis=1).astype(np.float32)
def construction_check(c):
    build_hist = T.tx.make_build_hist(c["ax"], c["mean"], c["std"]); chk = []
    for t in (500, 100000, 202100, c["TE_LO"], c["TE_LO"] + 5000, c["Tn"] - 800):
        H1 = hist_all(c, t); H0 = build_hist(np.full(c["NG"], t), c["PALL"])
        A1 = aux_all(c, t); A0 = c["aux_chunked"](np.full(c["NG"], t), c["PALL"])
        chk.append({"t": int(t), "hist_max_abs_diff": float(np.nanmax(np.abs(H1 - H0))),
                    "aux_max_abs_diff_vs_chunked": float(np.nanmax(np.abs(np.nan_to_num(A1) - np.nan_to_num(A0)))),
                    "aux_finite_mask_equal": bool(np.array_equal(np.isfinite(A1), np.isfinite(A0)))}); del H0, A0
    assert all(x["hist_max_abs_diff"] == 0.0 for x in chk), 'Whole-row and per-key historical tensors disagree.'
    assert all(x["aux_finite_mask_equal"] and x["aux_max_abs_diff_vs_chunked"] < 1e-4 for x in chk), 'Auxiliary features fail the alignment or floating-point tolerance check.'
    return chk

def scan(run_root, only="", want_done=True):
    out = []
    if not os.path.isdir(run_root): return out
    for d in sorted(os.listdir(run_root)):
        rp = os.path.join(run_root, d, "record.json")
        if not os.path.exists(rp): continue
        try: rec = json.load(io.open(rp, encoding="utf-8"))
        except Exception: continue
        if "_resumed_" in d: continue
        if want_done and not (rec.get("status") == "done" and rec.get("reload_check_pass")): continue
        if only and only not in rec.get("task_key", ""): continue
        out.append((d, rec))
    return out

def eval_run(c, d, rec, run_root, window="test", amp="", batch=192, steplimit=False, limit_issues=0):
    DEV, feat, Tn, PALL, NG = c["DEV"], c["feat"], c["Tn"], c["PALL"], c["NG"]
    leads = [int(x) for x in rec["leads"]]; nL = len(leads); Larr = np.array(leads)
    lo, hi = (c["TE_LO"], Tn) if window == "test" else (c["VA_LO"], c["VA_HI"] + 1)
    issues = np.arange(lo, hi - max(leads))              
    if limit_issues: issues = issues[:limit_issues]
    is_var = (rec.get("variant") == "loss1_3")             
    ckpts = [("last", os.path.join(run_root, d, "last.pt"))] if is_var else [("best", os.path.join(run_root, d, "best.pt"))]
    if steplimit and not is_var and os.path.exists(os.path.join(run_root, d, "step_limit_best.pt")): ckpts.append(("steplimit", os.path.join(run_root, d, "step_limit_best.pt")))
    amps = (torch.autocast("cuda", dtype=torch.bfloat16) if amp == "bf16" else (torch.autocast("cuda", dtype=torch.float16) if amp == "fp16" else None))
    sums = []
    for cname, cpath in ckpts:
        tag = f"{d}__{window}{'__steplimit' if cname == 'steplimit' else ('__last' if cname == 'last' else '')}{'__%06d' % limit_issues if limit_issues else ''}"
        out_npz = os.path.join(OUTD, tag + ".npz")
        if os.path.exists(out_npz): log(f"Already exists. Skipping: {tag}.npz"); continue
        m = T.tx.build_model(rec["arch"], nL * 4, nL * 2).to(DEV)
        m.load_state_dict(torch.load(cpath, map_location=DEV, weights_only=True)); m.eval()
        err_sum = np.zeros((len(issues), nL), np.float64); cnt = np.zeros((len(issues), nL), np.int32); inp_bad = np.zeros(len(issues), np.int32)
        mae_list = (rec["best_reload_mae_per_lead"] if cname == "best" else (rec["checks"][-1]["mae_per_lead"] if cname == "last" else rec.get("selection_at_step_limit", {}).get("best_mae_per_lead")))
        t0 = time.time(); mx = 0.0
        with torch.no_grad():
            for i, t in enumerate(issues):
                H = hist_all(c, t); A = aux_all(c, t); TF = tf_all(c, t, leads)
                ok_in = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & np.isfinite(H).all(axis=(1, 2))
                inp_bad[i] = int((~ok_in).sum())
                sc = np.asarray(feat[np.minimum(t + Larr, Tn - 1)][:, :, 0:2])
                lab_ok = np.isfinite(sc).all(axis=2) & ~((sc[..., 0] == 0) & (sc[..., 1] == 0)) & ((t + Larr) < Tn)[:, None]
                true = np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0
                m0 = np.stack([np.degrees(np.arctan2(c["ax"]["M0S"][min(t + L, Tn - 1)].astype(np.float64), c["ax"]["M0C"][min(t + L, Tn - 1)].astype(np.float64))) % 360.0 for L in leads])
                HT = torch.tensor(np.ascontiguousarray(H[ok_in]), device=DEV); AT = torch.tensor(np.ascontiguousarray(A[ok_in]), device=DEV)
                TFT = torch.tensor(np.ascontiguousarray(TF[ok_in]), device=DEV); PT = torch.tensor(PALL[ok_in], dtype=torch.long, device=DEV)
                outs = []
                for b0 in range(0, HT.shape[0], batch):
                    sl = slice(b0, b0 + batch)
                    if amps is None: o = m(HT[sl], AT[sl], PT[sl], TFT[sl])
                    else:
                        with amps: o = m(HT[sl], AT[sl], PT[sl], TFT[sl])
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
        tot = err_sum.sum(0); n_tot = cnt.sum(0); mae = tot / np.maximum(n_tot, 1)
        np.savez_compressed(out_npz, issue_idx=issues.astype(np.int32), leads=Larr, err_sum=err_sum, cnt=cnt, input_invalid_grid_count=inp_bad,
                            amp=amp or "fp32", checkpoint=cname, mae_per_lead=mae)
        summ = {"task_key": rec["task_key"], "run_dir": d, "checkpoint": cname, "window": window, "n_issues": int(len(issues)), "issue_range": [int(issues[0]), int(issues[-1])],
                "n_valid_per_lead": n_tot.tolist(), "mae_per_lead": [round(float(x), 6) for x in mae], "mae_equal_mean": round(float(mae.mean()), 6),
                "val_2024_mae_per_lead_of_this_ckpt": mae_list, "decode_numpy_vs_torch_max_deg": mx, "amp": amp or "fp32", "seconds": round(time.time() - t0, 1),
                "sec_per_issue": round((time.time() - t0) / max(len(issues), 1), 5), "best_sha256": rec.get("checkpoints", {}).get("best_sha256"),
                "target_mode": rec["target_mode"], "group": rec["group"], "arch": rec["arch"], "seed": rec["seed"], "resumed": rec.get("resumed"), "batch": batch,
                "best_step": rec.get("best_step"), "variant": rec.get("variant")}
        C.atomic_json(summ, out_npz.replace(".npz", ".json"))
        log(f"✓ {tag} equal weights={summ['mae_equal_mean']} per lead={summ['mae_per_lead']} n (first lead)={int(n_tot[0])} elapsed={summ['seconds']}s ({summ['sec_per_issue']} s/ replicates) decoding check={mx:.1e}")
        sums.append(summ)
        del m; gc.collect(); torch.cuda.empty_cache()
    return sums

def baselines(c, window="test"):
    'Baselines.'
    out = os.path.join(OUTD, f"baselines__{window}.npz")
    if os.path.exists(out): log('Baseline already exists'); return
    feat, Tn = c["feat"], c["Tn"]; res = {}
    for gname, leads in (("short", [1, 3, 6, 12, 24, 48, 72]), ("long", [120, 168, 240, 360, 540, 720]), ("180d", [4320])):
        lo, hi = (c["TE_LO"], Tn) if window == "test" else (c["VA_LO"], c["VA_HI"] + 1)
        for L in leads:
            issues = np.arange(lo, hi - L); es_p = np.zeros(len(issues)); es_m = np.zeros(len(issues)); n_by = np.zeros(len(issues), np.int32)
            ax = c["ax"]
            for i, t in enumerate(issues):
                sc = np.asarray(feat[t + L, :, 0:2]); ok = np.isfinite(sc).all(axis=1) & ~((sc[:, 0] == 0) & (sc[:, 1] == 0))
                true = np.degrees(np.arctan2(sc[ok, 0].astype(np.float64), sc[ok, 1].astype(np.float64))) % 360.0
                pers = np.degrees(np.arctan2(feat[t, ok, 0].astype(np.float64), feat[t, ok, 1].astype(np.float64))) % 360.0
                m0 = np.degrees(np.arctan2(ax["M0S"][t + L][ok].astype(np.float64), ax["M0C"][t + L][ok].astype(np.float64))) % 360.0
                ep = np.abs(pers - true) % 360.0; em = np.abs(m0 - true) % 360.0
                es_p[i] = np.where(ep <= 180, ep, 360 - ep).sum(); es_m[i] = np.where(em <= 180, em, 360 - em).sum(); n_by[i] = int(ok.sum())
            res[f"{gname}_L{L}_issue_idx"] = issues.astype(np.int32); res[f"{gname}_L{L}_persistence_sum"] = es_p
            res[f"{gname}_L{L}_m0_sum"] = es_m; res[f"{gname}_L{L}_n"] = n_by
            log(f"  baseline {gname} L{L}: Persistence={es_p.sum()/n_by.sum():.4f} M0={es_m.sum()/n_by.sum():.4f} n={int(n_by.sum())}")
    np.savez_compressed(out, **res)

def pending(c, window, only, steplimit_roots):
    jobs = []
    for rr, sl in steplimit_roots:
        for d, rec in scan(rr, only):
            if rec.get("variant") == "loss1_3": tags = [f"{d}__{window}__last"]          
            else:
                tags = [f"{d}__{window}"]
                if sl and os.path.exists(os.path.join(rr, d, "step_limit_best.pt")): tags.append(f"{d}__{window}__steplimit")
            for tg in tags:
                if not os.path.exists(os.path.join(OUTD, tg + ".npz")): jobs.append((rr, sl, d, rec)); break
    return jobs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="test", choices=["test", "val"]); ap.add_argument("--only", default="")
    ap.add_argument("--limit-issues", type=int, default=0); ap.add_argument("--amp", default="", choices=["", "bf16", "fp16"])
    ap.add_argument("--batch", type=int, default=192); ap.add_argument("--follow", action="store_true")
    ap.add_argument("--poll-s", type=int, default=120)
    a = ap.parse_args()
    c = setup(); chk = construction_check(c); log(f"Construction check: {json.dumps(chk, ensure_ascii=False)}")
    C.atomic_json({"created": C.now(), "checks": chk, "code_sha256": C.sha256_file(os.path.abspath(__file__))}, os.path.join(OUTD, "construction_check.json"))
    roots = [(os.path.join(C.RUNS, "formal"), False), (os.path.join(C.RUNS, "c1_short"), True)]
    baselines(c, a.window)
    idle = 0
    while True:
        jobs = pending(c, a.window, a.only, roots)
        if not jobs:
            if not a.follow: break
            try: qs = json.load(io.open(os.path.join(C.GPUQ, "queue_status.json"), encoding="utf-8")).get("status")
            except Exception: qs = None
            if str(qs) in ("all_done", "finished_with_issues", "stopped_gate_fail", "stopped_consecutive_failures", "crashed"):
                idle += 1
                if idle >= 3: log(f"queuestatus {qs} None run → mode "); break
            time.sleep(a.poll_s); continue
        idle = 0
        for rr, sl, d, rec in jobs:
            try: eval_run(c, d, rec, rr, a.window, a.amp, a.batch, steplimit=sl, limit_issues=a.limit_issues)
            except Exception as e: log(f"✗ evaluation failed {d}: {e!r}")
        if not a.follow: break
    log('evaluation process ended')
if __name__ == "__main__":
    main()
