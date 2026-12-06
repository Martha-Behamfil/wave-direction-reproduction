# -*- coding: utf-8 -*-
'R3 eval.'



import os, sys, io, json, time, gc, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r3_common as C
C.setup_paths()
import numpy as np
import torch
import _tx_common as tx
import r3_train_v2 as T
from r2_target import decode_deg_np

OUTD = os.path.join(C.RUNS, "eval3"); os.makedirs(OUTD, exist_ok=True)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def setup():
    log('Loading time axis ...'); ax = tx.load_axis(); log('Time axis ready')
    cache, _ = C.get_cache()
    coef = np.load(os.path.join(C.NEW, "h10_m0_cols279_302_by_hour.npy"), mmap_mode="r")
    m0n = T.NewM0(os.path.join(C.NEW, "m0_table.npz"))
    mean, std = tx.channel_stats(ax); _, aux_chunked = tx.make_build_aux(ax)
    ctx = {"ax": ax, "cache": cache, "coef": coef, "m0n": m0n, "feat": ax["feat"], "NG": int(ax["n"]), "ctxN": int(tx.CTX), "mean": mean, "std": std,
           "aux_chunked": aux_chunked, "TE_LO": int(ax["te_lo"]), "Tn": int(ax["T"]), "PALL": np.arange(int(ax["n"])), "DEV": "cuda" if torch.cuda.is_available() else "cpu"}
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
    A = c["cache"].gather(np.full(c["NG"], t), c["PALL"]).copy(); A[:, T.SLOT] = c["coef"][t]
    return np.concatenate([A, np.broadcast_to(c["ax"]["SLOW11"][t], (c["NG"], c["ax"]["SLOW11"].shape[1]))], axis=1).astype(np.float32)
def tf_all(c, t, leads):
    ax, NG, m0n = c["ax"], c["NG"], c["m0n"]; cols = []
    for L in leads:
        srow, crow = m0n.row(ax["doy"][t + L], ax["hour"][t + L])
        cols += [srow.astype(np.float32), crow.astype(np.float32), np.full(NG, ax["CALS"][t + L], np.float32), np.full(NG, ax["CALC"][t + L], np.float32)]
    return np.stack(cols, axis=1).astype(np.float32)
def construction_check(c):
    build_hist = tx.make_build_hist(c["ax"], c["mean"], c["std"]); chk = []
    for t in (500, 100000, 202100, c["TE_LO"], c["Tn"] - 800):
        H1 = hist_all(c, t); H0 = build_hist(np.full(c["NG"], t), c["PALL"])
        chk.append({"t": int(t), "hist_max_abs_diff": float(np.nanmax(np.abs(H1 - H0)))})
        del H0
    assert all(x["hist_max_abs_diff"] == 0.0 for x in chk), chk
    return chk
def scan(root, only=""):
    out = []
    if not os.path.isdir(root): return out
    for d in sorted(os.listdir(root)):
        rp = os.path.join(root, d, "record.json")
        if not os.path.exists(rp) or "_resumed_" in d: continue
        try: rec = json.load(io.open(rp, encoding="utf-8"))
        except Exception: continue
        if rec.get("status") != "done" or not rec.get("reload_check_pass"): continue
        if only and only not in rec.get("task_key", ""): continue
        out.append((d, rec))
    return out
def eval_run(c, d, rec, root, window="test", amp="", batch=192, limit_issues=0):
    DEV, feat, Tn, PALL, NG, m0n = c["DEV"], c["feat"], c["Tn"], c["PALL"], c["NG"], c["m0n"]
    leads = [int(x) for x in rec["leads"]]; nL = len(leads); maxL = max(leads); Larr = np.array(leads)
    issues = np.arange(c["TE_LO"], Tn - maxL)
    if limit_issues: issues = issues[:limit_issues]
    tag = f"{d}__{window}{'__%06d' % limit_issues if limit_issues else ''}"
    out_npz = os.path.join(OUTD, tag + ".npz")
    if os.path.exists(out_npz): log(f"Already exists. Skipping: {tag}.npz"); return
    m = T.make_model(rec["arch"], nL * 4, nL * 2).to(DEV)
    m.load_state_dict(torch.load(os.path.join(root, d, "best.pt"), map_location=DEV, weights_only=True)); m.eval()
    amps = (torch.autocast("cuda", dtype=torch.bfloat16) if amp == "bf16" else None)
    err_sum = np.zeros((len(issues), nL), np.float64); cnt = np.zeros((len(issues), nL), np.int32); inp_bad = np.zeros(len(issues), np.int32)
    t0 = time.time(); mx = 0.0
    with torch.no_grad():
        for i, t in enumerate(issues):
            H = hist_all(c, t); A = aux_all(c, t); TF = tf_all(c, t, leads)
            ok_in = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & np.isfinite(H).all(axis=(1, 2))
            inp_bad[i] = int((~ok_in).sum())
            sc = np.asarray(feat[np.minimum(t + Larr, Tn - 1)][:, :, 0:2])
            lab_ok = np.isfinite(sc).all(axis=2) & ~((sc[..., 0] == 0) & (sc[..., 1] == 0)) & ((t + Larr) < Tn)[:, None]
            true = np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0
            m0 = np.stack([m0n.deg_row(c["ax"]["doy"][t + L], c["ax"]["hour"][t + L]) for L in leads])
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
                        amp=amp or "fp32", checkpoint="best", mae_per_lead=mae)
    summ = {"task_key": rec["task_key"], "run_dir": d, "window": window, "n_issues": int(len(issues)), "n_valid_per_lead": n_tot.tolist(),
            "mae_per_lead": [round(float(x), 6) for x in mae], "mae_equal_mean": round(float(mae.mean()), 6),
            "val2024_mae_per_lead_of_this_ckpt": rec.get("best_reload_mae_per_lead"), "decode_numpy_vs_torch_max_deg": mx,
            "seconds": round(time.time() - t0, 1), "best_sha256": (rec.get("checkpoints") or {}).get("best_sha256"),
            "target_mode": rec["target_mode"], "group": rec["group"], "arch": rec["arch"], "seed": rec["seed"], "resumed": rec.get("resumed"),
            "r3": rec.get("r3")}
    C.atomic_json(summ, out_npz.replace(".npz", ".json"))
    log(f"✓ {tag} equal weights={summ['mae_equal_mean']} per lead={summ['mae_per_lead']} n (first lead)={int(n_tot[0])} elapsed={summ['seconds']}s decoding check={mx:.1e}")
    del m; gc.collect(); torch.cuda.empty_cache()
def baselines(c, window="test"):
    out = os.path.join(OUTD, f"baselines__{window}.npz")
    if os.path.exists(out): log('Baseline already exists'); return
    feat, Tn, m0n = c["feat"], c["Tn"], c["m0n"]; ax = c["ax"]; res = {}
    for gname, leads in (("long", [120, 168, 240, 360, 540, 720]), ("180d", [4320]), ("short", [1, 3, 6, 12, 24, 48, 72])):
        for L in leads:
            issues = np.arange(c["TE_LO"], Tn - L); es_p = np.zeros(len(issues)); es_m = np.zeros(len(issues)); n_by = np.zeros(len(issues), np.int32)
            for i, t in enumerate(issues):
                sc = np.asarray(feat[t + L, :, 0:2]); ok = np.isfinite(sc).all(axis=1) & ~((sc[:, 0] == 0) & (sc[:, 1] == 0))
                true = np.degrees(np.arctan2(sc[ok, 0].astype(np.float64), sc[ok, 1].astype(np.float64))) % 360.0
                pers = np.degrees(np.arctan2(feat[t, ok, 0].astype(np.float64), feat[t, ok, 1].astype(np.float64))) % 360.0
                m0 = m0n.deg(np.full(int(ok.sum()), ax["doy"][t + L]), np.full(int(ok.sum()), ax["hour"][t + L]), np.where(ok)[0])
                ep = np.abs(pers - true) % 360.0; em = np.abs(m0 - true) % 360.0
                es_p[i] = np.where(ep <= 180, ep, 360 - ep).sum(); es_m[i] = np.where(em <= 180, em, 360 - em).sum(); n_by[i] = int(ok.sum())
            res[f"{gname}_L{L}_issue_idx"] = issues.astype(np.int32); res[f"{gname}_L{L}_persistence_sum"] = es_p
            res[f"{gname}_L{L}_m0full_sum"] = es_m; res[f"{gname}_L{L}_n"] = n_by
            log(f"  baseline (new M0) {gname} L{L}: Persistence={es_p.sum()/n_by.sum():.4f} M0={es_m.sum()/n_by.sum():.4f} n={int(n_by.sum())}")
    np.savez_compressed(out, **res)
def pending(c, only):
    jobs = [(ROOTV2, d, rec) for d, rec in scan(ROOTV2, only)]
    return [j for j in jobs if not os.path.exists(os.path.join(OUTD, f"{j[1]}__test.npz"))]
ROOTV2 = os.path.join(C.RUNS, "v2")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="test"); ap.add_argument("--only", default=""); ap.add_argument("--amp", default="", choices=["", "bf16"])
    ap.add_argument("--batch", type=int, default=192); ap.add_argument("--follow", action="store_true"); ap.add_argument("--poll-s", type=int, default=120)
    ap.add_argument("--limit-issues", type=int, default=0)
    a = ap.parse_args()
    c = setup(); chk = construction_check(c); log(f"Construction check: {json.dumps(chk, ensure_ascii=False)}")
    C.atomic_json({"created": C.now(), "checks": chk, "code_sha256": C.sha256_file(os.path.abspath(__file__))}, os.path.join(OUTD, "construction_check.json"))
    baselines(c, a.window)
    idle = 0
    while True:
        jobs = pending(c, a.only)
        if not jobs:
            if not a.follow: break
            try: qs = json.load(io.open(os.path.join(C.GPUQ, "queue_status.json"), encoding="utf-8")).get("status")
            except Exception: qs = None
            if str(qs) in ("all_done", "finished_with_issues", "stopped_gate_fail", "stopped_consecutive_failures", "crashed"):
                idle += 1
                if idle >= 3: log(f"queue {qs} None → "); break
            time.sleep(a.poll_s); continue
        idle = 0
        for root, d, rec in jobs:
            try: eval_run(c, d, rec, root, a.window, a.amp, a.batch, limit_issues=a.limit_issues)
            except Exception as e: log(f"✗ evaluation failed {d}: {e!r}")
        if not a.follow: break
    log('evaluation process ended')
if __name__ == "__main__":
    main()
