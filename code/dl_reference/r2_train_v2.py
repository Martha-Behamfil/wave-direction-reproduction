# -*- coding: utf-8 -*-
'R2 train v2.'










import os, sys, json, io, time, copy, hashlib, argparse, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2b_common as C
C.setup_paths()
import numpy as np
import torch
import torch.nn as nn
import _tx_common as tx
from r2_target import make_m0_deg, make_targets_r2, decode_deg_np, MODES

PROTOCOL = C.load_protocol()
EXP_VERSION = "r2shared4096_v1"
KEYHASH_STEPS = int(os.environ.get("R2B_KEYHASH_STEPS", "50"))     
NUMERICS_VERSION = "n1"     

def task_key(group, arch, seed, target, variant=None):
    k = f"{arch}×{group}×s{seed}×{EXP_VERSION}×{target}"
    return k + (f"×{variant}" if variant else "")

def safe(s):
    return s.replace("×", "__").replace(" ", "_")

def hyper(arch):
    'Hyper.'
    if arch in ("itrans", "patchtst", "autoformer", "timesnet"):
        return 5e-4, 96, (1.0 if arch == "itrans" else None)
    if arch == "convlstm_spatial":
        return 1e-3, 64, None
    return 1e-3, 128, None


_PACKS = {}
def build_val_pack(ax, group, aux_chunked, cache, backend="chunked", log=print):
    if group in _PACKS:
        return _PACKS[group]
    import builtins
    v = C.load_val_list(group)
    leads = [int(x) for x in v["leads"]]
    t = v["issue_idx"].astype(np.int64); p = v["grid_id"].astype(np.int64)
    assert np.array_equal(v["target_idx"], t[:, None] + np.array(leads)[None, :]), 'Validation target_idx differs from issue+lead.'
    ok = v["valid"].copy()
    feat = ax["feat"]
    for L in leads:                                   
        s = feat[t + L, p, 0]; c = feat[t + L, p, 1]
        ok &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
    n_list = len(t)
    A = (np.concatenate([cache.gather(t, p), ax["SLOW11"][t]], axis=1) if backend == "cache"
         else aux_chunked(t, p).astype(np.float32))
    TF = tx.make_tgtfeat(ax, leads)(t, p)
    ok &= np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1)
    t, p, A, TF = t[ok], p[ok], A[ok], TF[ok]
    mean, std = tx.channel_stats(ax)
    H = tx.make_build_hist(ax, mean, std)(t, p)
    sc = np.asarray(feat[t[:, None] + np.array(leads)[None, :], p[:, None], 0:2], dtype=np.float32)
    m0 = make_m0_deg(ax)
    pack = dict(leads=leads, issue_idx=t, grid_id=p, H=torch.tensor(H), A=torch.tensor(A), TF=torch.tensor(TF),
                pt=torch.tensor(p, dtype=torch.long), M0=torch.tensor(np.stack([m0(t + L, p) for L in leads], axis=1)),
                Ysc=torch.tensor(np.nan_to_num(sc).reshape(len(t), -1)),
                true_deg=torch.tensor(np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0),
                n_list=int(n_list), n_valid=int(ok.sum()), val_file_sha256=v["file_sha256"], backend=backend)
    _PACKS[group] = pack
    log(f"  Validation bundle [{group}]: valid {pack['n_valid']}/{n_list} key, {len(leads)} leads, featurespath={backend}")
    return pack

def train(ax, cache, group, arch, seed, target, run_root, steps_total=8000, val_every=250, aux_backend="cache",
          val_backend="chunked", resume="never", log=print, loss_leads=None, extend_to=None, variant=None):
    'Train.'
    assert target in MODES
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    key = task_key(group, arch, seed, target, variant)
    odir = os.path.join(run_root, safe(key)); os.makedirs(odir, exist_ok=True)
    REC_F = os.path.join(odir, "record.json"); BEST = os.path.join(odir, "best.pt"); LAST = os.path.join(odir, "last.pt")
    RECF = os.path.join(odir, "recovery.pt"); RECV = os.path.join(odir, "recovery_prev.pt")
    def atomic_torch(obj, path):
        tmp = path + ".wtmp"; torch.save(obj, tmp); os.replace(tmp, path)
    m0_deg = make_m0_deg(ax); mean, std = tx.channel_stats(ax)
    build_hist = tx.make_build_hist(ax, mean, std)
    build_aux_orig, aux_chunked = tx.make_build_aux(ax)
    spatial = (arch == "convlstm_spatial")
    PIDS = None
    if spatial:
        PIDS = spatial_patch_table()
        def hist_of(t, p):
            from fullwindow_v2_core import spatial_patches
            return spatial_patches(ax["feat"], t, p, PIDS, mean, std, context=168)
    else:
        hist_of = build_hist
    SLOW11 = ax["SLOW11"]
    if aux_backend == "cache":
        def aux_fn(t, p): return np.concatenate([cache.gather(t, p), SLOW11[t]], axis=1)
    else:
        def aux_fn(t, p): return build_aux_orig(t, p)
    pack = build_val_pack(ax, group, aux_chunked, cache, val_backend, log)
    leads = pack["leads"]; maxL = max(leads); nL = len(leads)
    tgt_dim, out_dim = nL * 4, nL * 2
    tgtfeat = tx.make_tgtfeat(ax, leads)
    targets = make_targets_r2(ax, leads, target, m0_deg)
    feat = ax["feat"]
    tlo = 168; thi = int(ax["tr_hi"]) - maxL - 1
    assert thi + maxL <= int(ax["tr_hi"]) - 1, 'Training target extends beyond the end of 2023.'
    assert int(pack["issue_idx"].max()) + maxL <= PROTOCOL["validation_target_last"], 'Validation target is outside the required interval.'
    lr, B, clip = hyper(arch)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); random.seed(seed)
    mdl = tx.build_model(arch, tgt_dim, out_dim).to(DEV)
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    lossf = nn.MSELoss()
    dev_inputs = {k: pack[k].to(DEV) for k in ("H", "A", "pt", "TF")} if not spatial else None
    n_params = sum(q.numel() for q in mdl.parameters())
    ih = hashlib.sha256()
    for q in mdl.parameters(): ih.update(q.detach().cpu().numpy().tobytes())
    init_params_sha256 = ih.hexdigest()          
    log(f"[{key}] parameters {n_params:,} lr={lr} batch={B} clip={clip} target={target} data loading={aux_backend} device={DEV}")
    
    loss_cols = None
    if loss_leads:
        idx = [leads.index(x) for x in loss_leads]
        loss_cols = torch.tensor([c for i in idx for c in (2 * i, 2 * i + 1)], device=DEV)

    rec = {"task_key": key, "exp_version": EXP_VERSION, "protocol": PROTOCOL["version"], "group": group, "arch": arch, "seed": seed,
           "target_mode": target, "leads": leads, "steps_planned": steps_total, "val_every": val_every, "validation_batch": PROTOCOL["validation_batch_limit"],
           "selection_rule": PROTOCOL["selection"], "batch": B, "lr": lr, "grad_clip": clip, "optimizer": "Adam", "n_params": n_params,
           "init_params_sha256": init_params_sha256, "numerics_version": NUMERICS_VERSION,
           "extension_rule": (' step , best after (best_step > 0.75× step ) → extend extend_to; '
                             ' extendafter ; step model range step_limit_state.pt / step_limit_best.pt' if extend_to else None),
           "variant": variant,
           "aux_backend": aux_backend, "val_backend": val_backend, "val_file_sha256": pack["val_file_sha256"], "n_val": pack["n_valid"],
           "loss_leads": loss_leads, "train_issue_window": [tlo, thi], "train_target_max_row_allowed": int(ax["tr_hi"]) - 1,
           "cache_signature": C.json.load(open(os.path.join(C.CACHE_DIR, "config.json"), encoding="utf-8"))["signature"] if aux_backend == "cache" else None,
           "code_sha256": {"r2_train_v2.py": C.sha256_file(os.path.abspath(__file__)), "_tx_common.py": C.sha256_file(os.path.join(C.R1, "_tx_common.py")),
                           "r2_target.py": C.sha256_file(os.path.join(C.T2CODE, "r2_target.py")), "feature_cache.py": C.sha256_file(os.path.join(C.H10TOOL, "feature_cache.py"))},
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn_enabled": torch.backends.cudnn.enabled,
                   "cudnn_benchmark": torch.backends.cudnn.benchmark, "gpu": (torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"),
                   "numpy": np.__version__, "python": sys.version.split()[0]},
           "started": C.now(), "status": "running", "checks": [], "resumed": False, "output_dir": odir}
    def save_rec():
        C.atomic_json(rec, REC_F)
    # resume
    start_step, best, best_step, best_state = 1, float("inf"), None, None
    if resume == "auto" and os.path.exists(RECF):
        ck = torch.load(RECF, map_location=DEV, weights_only=False)
        if ck.get("task_key") == key:
            mdl.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
            start_step = int(ck["step"]) + 1; best = float(ck["best_score"]); best_step = ck.get("best_step")
            random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); rng.bit_generator.state = ck["rng_gen"]
            torch.set_rng_state(ck["torch_cpu"].cpu())
            if DEV == "cuda" and ck.get("torch_cuda") is not None:
                try: torch.cuda.set_rng_state_all([s.cpu() for s in ck["torch_cuda"]])
                except Exception: pass
            if os.path.exists(BEST):
                best_state = torch.load(BEST, map_location=DEV, weights_only=True)
            rec["resumed"] = True; rec["resumed_from_step"] = int(ck["step"])
            
            if os.path.exists(REC_F):
                try:
                    old = C.json.load(io.open(REC_F, encoding="utf-8"))
                    if old.get("task_key") == key:
                        rec["checks"] = [c for c in old.get("checks", []) if int(c["step"]) <= int(ck["step"])]
                        rec["batch_keys_sha256_segments"] = old.get("batch_keys_sha256_segments", [])
                        rec["first_started"] = old.get("first_started", old.get("started"))
                        rec["resume_events"] = old.get("resume_events", []) + [{"from_step": int(ck["step"]), "at": C.now(), "pid": os.getpid()}]
                        rec["batch_keys_first_steps"] = old.get("batch_keys_first_steps", [])
                        rec["train_target_max_row_observed"] = old.get("train_target_max_row_observed")
                        rec["init_params_sha256"] = old.get("init_params_sha256", init_params_sha256)
                except Exception as e:   
                    log(f" (Could not read the old record. Recomputing: {e!r})")
            log(f"  Resume from step={ck['step']} ( : resume None , 2.4)")
    rec["start_step"] = start_step
    seg_start = start_step

    def label_ok(t, p):
        m = np.ones(len(t), bool)
        for L in leads:
            s = feat[t + L, p, 0]; c = feat[t + L, p, 1]
            m &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
        return m
    def sample(Bsz):
        'Sample.'
        for _ in range(30):
            anchor = rng.integers(tlo + 72, thi - 72)
            t = anchor + rng.integers(-72, 73, size=Bsz * 2)
            t = np.clip(t, tlo, thi)
            p = rng.integers(0, ax["n"], size=Bsz * 2)
            A = aux_fn(t, p); TF = tgtfeat(t, p)
            ok = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & label_ok(t, p)
            if ok.sum() >= Bsz:
                return t[ok][:Bsz], p[ok][:Bsz], A[ok][:Bsz].astype(np.float32), TF[ok][:Bsz]
        raise RuntimeError('Sampling failed')
    def val_inputs(sl):
        if spatial:
            from fullwindow_v2_core import spatial_patches
            Hp = spatial_patches(ax["feat"], pack["issue_idx"][sl], pack["grid_id"][sl], PIDS, mean, std, context=168)
            return (torch.tensor(Hp, device=DEV), pack["A"][sl].to(DEV), pack["pt"][sl].to(DEV), pack["TF"][sl].to(DEV))
        return dev_inputs["H"][sl], dev_inputs["A"][sl], dev_inputs["pt"][sl], dev_inputs["TF"][sl]
    def evaluate_here():
        mdl.eval(); nLv = nL; N = pack["n_valid"]; bs = PROTOCOL["validation_batch_limit"]
        err_sum = torch.zeros(nLv, dtype=torch.float64); sq = 0.0; cnt = 0
        with torch.no_grad():
            for i in range(0, N, bs):
                sl = slice(i, min(i + bs, N))
                out = mdl(*val_inputs(sl))
                o3 = out.reshape(out.shape[0], nLv, 2).double().cpu()
                m0 = pack["M0"][sl]; td = pack["true_deg"][sl]
                ang = torch.rad2deg(torch.atan2(o3[..., 0], o3[..., 1]))
                deg = ang % 360.0 if target == "direct" else (m0 + ang) % 360.0
                err = torch.abs((deg - td + 180.0) % 360.0 - 180.0)
                err_sum += err.sum(0); cnt += err.shape[0]
                if target == "direct":
                    a = o3
                else:
                    th = torch.deg2rad(m0) + torch.atan2(o3[..., 0], o3[..., 1])
                    a = torch.stack([torch.sin(th), torch.cos(th)], dim=-1)
                sq += float(((a - pack["Ysc"][sl].reshape(-1, nLv, 2).double()) ** 2).sum())
        mdl.train()
        mae = (err_sum / cnt).numpy()
        return [float(x) for x in mae], float(mae.mean()), sq / (cnt * nLv * 2)

    keys_all = hashlib.sha256(); keys_detail = []
    steps_planned0 = steps_total
    acc = {"aux_s": 0.0, "hist_s": 0.0, "gpu_s": 0.0, "steps": 0, "train_loss_sum": 0.0}
    max_target_row = -1
    if DEV == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    step = start_step - 1
    while step < steps_total:
        step += 1
        t0 = time.perf_counter()
        t, p, A, TF = sample(B)
        ta = time.perf_counter(); acc["aux_s"] += ta - t0
        mt = int(t.max()); max_target_row = max(max_target_row, mt + maxL)
        assert mt + maxL <= int(ax["tr_hi"]) - 1
        H = hist_of(t, p).astype(np.float32)
        th_ = time.perf_counter(); acc["hist_s"] += th_ - ta
        Y = targets(t, p)
        if step <= KEYHASH_STEPS and step >= start_step:      
            keys_detail.append({"step": step, "keys_sha256": hashlib.sha256(t.astype(np.int64).tobytes() + p.astype(np.int64).tobytes()).hexdigest(),
                                "feat_sha256": hashlib.sha256(A.tobytes()).hexdigest(), "t_first4": [int(x) for x in t[:4]], "p_first4": [int(x) for x in p[:4]],
                                "hist_sha256": hashlib.sha256(H.tobytes()).hexdigest(), "tgtfeat_sha256": hashlib.sha256(TF.tobytes()).hexdigest()})
        keys_all.update(t.astype(np.int64).tobytes()); keys_all.update(p.astype(np.int64).tobytes())
        yT = torch.tensor(Y, device=DEV)
        if loss_cols is not None: yT = yT.index_select(1, loss_cols)
        opt.zero_grad()
        out = mdl(torch.tensor(H, device=DEV), torch.tensor(A, device=DEV), torch.tensor(p, dtype=torch.long, device=DEV), torch.tensor(TF, device=DEV))
        loss = lossf(out.index_select(1, loss_cols) if loss_cols is not None else out, yT)
        loss.backward()
        if not torch.isfinite(loss):
            rec["status"] = "failed_nonfinite_loss"; rec["failed_step"] = step; save_rec(); raise RuntimeError(f"loss nonfinite @ {step}")
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), clip)
        opt.step()
        if DEV == "cuda": torch.cuda.synchronize()
        tg = time.perf_counter(); acc["gpu_s"] += tg - th_; acc["steps"] += 1; acc["train_loss_sum"] += loss.item()
        if step % val_every == 0 or step == steps_total:
            tv = time.perf_counter()
            mae, score, mse = evaluate_here()
            mae_ref, score_ref, mse_ref = None, None, None
            rec["checks"].append({"step": step, "mae_per_lead": [round(x, 6) for x in mae], "score_equal_mean_mae": round(score, 6),
                                 "joint_mse_abs": mse, "train_loss_mean_since_last": acc["train_loss_sum"] / max(acc["steps"], 1),
                                 "batch_keys_sha256": keys_all.hexdigest(),
                                 "sec_aux_per_step": acc["aux_s"] / max(acc["steps"], 1), "sec_hist_per_step": acc["hist_s"] / max(acc["steps"], 1),
                                 "sec_gpu_per_step": acc["gpu_s"] / max(acc["steps"], 1), "sec_val": round(time.perf_counter() - tv, 3),
                                 "elapsed_s": round(time.time() - t_start, 1)})
            acc = {"aux_s": 0.0, "hist_s": 0.0, "gpu_s": 0.0, "steps": 0, "train_loss_sum": 0.0}
            if score < best:
                best, best_step = score, step; best_state = copy.deepcopy(mdl.state_dict()); atomic_torch(best_state, BEST)
            rec.update(best_step=best_step, best_score=best, last_step=step, last_score=score, batch_keys_sha256_so_far=keys_all.hexdigest(),
                       train_target_max_row_observed=int(max_target_row))
            
            if os.path.exists(RECF):
                try: os.replace(RECF, RECV)
                except OSError: pass
            atomic_torch({"model": mdl.state_dict(), "optimizer": opt.state_dict(), "step": step, "best_score": best, "best_step": best_step,
                          "task_key": key, "rng_py": random.getstate(), "rng_np": np.random.get_state(), "rng_gen": rng.bit_generator.state,
                          "torch_cpu": torch.get_rng_state(), "torch_cuda": (torch.cuda.get_rng_state_all() if DEV == "cuda" else None)}, RECF)
            save_rec()
            log(f"  [{key}] {step}/{steps_total} mean circular MAE={score:.4f} (best {best:.4f}@{best_step}) train={rec['checks'][-1]['train_loss_mean_since_last']:.4f} "
                f"per lead={[round(x, 2) for x in mae]} elapsed={rec['checks'][-1]['elapsed_s']}s")
            
            if step == steps_planned0 and extend_to:
                rec["selection_at_step_limit"] = {"best_step": best_step, "best_score": best, "extended": bool(best_step > 0.75 * steps_planned0),
                                                  "mae_per_lead_at_limit": [round(x, 6) for x in mae], "joint_mse_abs_at_limit": mse}
                if best_step > 0.75 * steps_planned0:
                    atomic_torch(copy.deepcopy(mdl.state_dict()), os.path.join(odir, "step_limit_state.pt"))
                    atomic_torch(copy.deepcopy(best_state), os.path.join(odir, "step_limit_best.pt"))
                    rec["selection_at_step_limit"]["best_mae_per_lead"] = [round(x, 6) for x in next(c["mae_per_lead"] for c in rec["checks"] if c["step"] == best_step)]
                    log(f" extend: {step} step best {best_step} ( after ) → resume {extend_to}")
                    steps_total = extend_to; rec["steps_planned"] = extend_to
    rec["steps_done"] = step
    rec["batch_keys_sha256_segments"] = rec.get("batch_keys_sha256_segments", []) + [{"start_step": seg_start, "end_step": step, "sha256": keys_all.hexdigest()}]
    kd_new = keys_detail
    if rec.get("resumed") and rec.get("batch_keys_first_steps"):
        kd_new = rec["batch_keys_first_steps"] + [k for k in keys_detail if k["step"] > rec["start_step"] - 1 and k["step"] > max(x["step"] for x in rec["batch_keys_first_steps"])]
    rec["batch_keys_first_steps"] = kd_new
    atomic_torch(copy.deepcopy(mdl.state_dict()), LAST)
    if best_state is None:
        best_state = copy.deepcopy(mdl.state_dict()); best_step = step; best = float("nan")
    
    m2 = tx.build_model(arch, tgt_dim, out_dim).to(DEV); m2.load_state_dict(torch.load(BEST, map_location=DEV, weights_only=True))
    saved_mdl = mdl; mdl = m2
    mae_b, score_b, mse_b = evaluate_here()
    mdl = saved_mdl
    rec.update(status="done", finished=C.now(), train_seconds=round(time.time() - t_start, 1), best_step=best_step, best_score=best,
               best_reload_score=score_b, best_reload_abs_diff=abs(score_b - best), best_reload_mae_per_lead=mae_b, best_reload_joint_mse_abs=mse_b,
               batch_keys_sha256_all=keys_all.hexdigest(), train_target_max_row_observed=int(max_target_row),
               batch_keys_sha256_all_scope=('all steps' if not rec.get("resumed") else "Last segment only. See batch_keys_sha256_segments and each validation record's batch_keys_sha256 for the full sequence."),
               peak_gpu_MiB=(torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else None),
               checkpoints={"best": "best.pt", "last": "last.pt", "best_sha256": C.sha256_file(BEST), "last_sha256": C.sha256_file(LAST)})
    rec["reload_check_pass"] = bool(abs(score_b - best) < 1e-9)
    save_rec()
    log(f"[{key}] Complete: best mean circular MAE={best:.4f}@{best_step} Reload difference={abs(score_b - best):.2e} elapsed {rec['train_seconds']}s")
    del m2
    return rec

def spatial_patch_table():
    gm = np.load(os.path.join(C.R1, "e2_data", "grid_mapping.npz"))
    Hg, Wg = int(gm["H"]), int(gm["W"]); PR, PC = gm["pt_to_row"].astype(int), gm["pt_to_col"].astype(int)
    rc2pt = {(PR[i], PC[i]): i for i in range(len(PR))}; PIDS = np.full((563, 7, 7), -1, dtype=int)
    for pt in range(563):
        for di in range(-3, 4):
            for dj in range(-3, 4):
                r = max(0, min(Hg - 1, PR[pt] + di)); c = max(0, min(Wg - 1, PC[pt] + dj))
                PIDS[pt, di + 3, dj + 3] = rc2pt.get((r, c), -1)
    return PIDS

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True, choices=["short", "long", "180d"]); ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--target", required=True, choices=list(MODES))
    ap.add_argument("--run-root", default=os.path.join(C.RUNS, "formal")); ap.add_argument("--steps", type=int, default=PROTOCOL["step_limit"])
    ap.add_argument("--val-every", type=int, default=PROTOCOL["validate_every"]); ap.add_argument("--aux-backend", default="cache", choices=["cache", "orig"])
    ap.add_argument("--val-backend", default="chunked", choices=["chunked", "cache"]); ap.add_argument("--resume", default="never", choices=["never", "auto"])
    ap.add_argument("--loss-leads", default="", help='Comma-separated leads to include in the dedicated C1 training loss.')
    ap.add_argument("--extend-to", type=int, default=None, help='Extend to this step count if the best checkpoint through --steps falls within its last quarter.')
    ap.add_argument("--variant", default=None, help='Run-key suffix (for example, loss1_3)')
    a = ap.parse_args()
    def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    t0 = time.time(); log(f"Loading time axis ...")
    ax = tx.load_axis(); log(f"Time axis ready ({time.time() - t0:.0f}s)")
    cache, _ = C.get_cache()
    rec = train(ax, cache, a.group, a.arch, a.seed, a.target, a.run_root, a.steps, a.val_every, a.aux_backend, a.val_backend, a.resume, log,
                loss_leads=[int(x) for x in a.loss_leads.split(",") if x.strip()] or None, extend_to=a.extend_to, variant=a.variant)

if __name__ == "__main__":
    main()
