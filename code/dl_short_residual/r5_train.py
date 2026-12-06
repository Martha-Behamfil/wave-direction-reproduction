# -*- coding: utf-8 -*-
'R5 train.'





import os, sys, json, io, time, copy, hashlib, argparse, random
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r5_common as C
C.setup_paths()
import numpy as np
import torch
import torch.nn as nn
import _tx_common as tx

PROTOCOL2 = json.load(open(os.path.join(C.EXTRACTED, "protocol.json"), encoding="utf-8"))
VAL_BATCH = int(PROTOCOL2["validation_batch_limit"])
KEYHASH_STEPS = 50
ARCHS, SEEDS = C.ARCHS, C.SEEDS


def valid_direction_np(sc):
    sc = np.asarray(sc)
    return np.isfinite(sc).all(axis=-1) & (sc != 0).any(axis=-1)

def anchor_sc(feat, t, pt):
    return np.asarray(feat[np.asarray(t), np.asarray(pt), 0:2], dtype=np.float32)

def anchor_deg_np(feat, t, pt):
    sc = anchor_sc(feat, t, pt).astype(np.float64)
    return np.degrees(np.arctan2(sc[..., 0], sc[..., 1]))

def make_targets_rp(ax, leads):
    feat = ax["feat"]
    def targets(t, pt):
        t = np.asarray(t); pt = np.asarray(pt)
        asc = anchor_sc(feat, t, pt).astype(np.float64)
        a = np.arctan2(asc[..., 0], asc[..., 1])                               
        y = np.zeros((len(t), len(leads), 2), np.float32)
        for li, L in enumerate(leads):
            sc = np.asarray(feat[t + L, pt, 0:2], dtype=np.float64)
            d = np.arctan2(sc[..., 0], sc[..., 1]) - a
            y[:, li, 0] = np.sin(d); y[:, li, 1] = np.cos(d)
        return np.nan_to_num(y).reshape(len(t), -1)
    return targets

def decode_rp_np(anchor_deg, out_sc):
    out_sc = np.asarray(out_sc, dtype=np.float64)
    ang = np.degrees(np.arctan2(out_sc[..., 0], out_sc[..., 1]))
    return (np.asarray(anchor_deg, dtype=np.float64)[..., None] + ang) % 360.0 if out_sc.ndim == 2 else (np.asarray(anchor_deg, dtype=np.float64) + ang) % 360.0

def hyper(arch):
    if arch in ("itrans", "patchtst", "autoformer", "timesnet"):
        return 5e-4, 96, (1.0 if arch == "itrans" else None)
    return 1e-3, 128, None


_PACKS = {}
def build_val_pack(ax, group, aux_chunked, cache, backend="chunked", log=print):
    if group in _PACKS:
        return _PACKS[group]
    vp = os.path.join(C.EXTRACTED, "validation_short.npz")
    vsha = C.sha256_file(vp)
    assert vsha == "70c872ed9b433d2da20d7108580e8dec4a86f40089bf6dec8af485f77e5602fb", 'The bundled validation list hash differs from the protocol.'
    v = dict(np.load(vp, allow_pickle=False)); v["file_sha256"] = vsha
    leads = [int(x) for x in v["leads"]]
    t = v["issue_idx"].astype(np.int64); p = v["grid_id"].astype(np.int64)
    assert np.array_equal(v["target_idx"], t[:, None] + np.array(leads)[None, :]), 'Validation target_idx differs from issue+lead.'
    ok = v["valid"].copy()
    feat = ax["feat"]
    asc = anchor_sc(feat, t, p)
    ok &= valid_direction_np(asc)                                             
    for L in leads:
        s = feat[t + L, p, 0]; c = feat[t + L, p, 1]
        ok &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
    n_list = len(t)
    A = (np.concatenate([cache.gather(t, p), ax["SLOW11"][t]], axis=1) if backend == "cache"
         else aux_chunked(t, p).astype(np.float32))
    TF = tx.make_tgtfeat(ax, leads)(t, p)
    ok &= np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1)
    t, p, A, TF, asc = t[ok], p[ok], A[ok], TF[ok], asc[ok]
    mean, std = tx.channel_stats(ax)
    H = tx.make_build_hist(ax, mean, std)(t, p)
    sc = np.asarray(feat[t[:, None] + np.array(leads)[None, :], p[:, None], 0:2], dtype=np.float32)
    pack = dict(leads=leads, issue_idx=t, grid_id=p, H=torch.tensor(H), A=torch.tensor(A), TF=torch.tensor(TF),
                pt=torch.tensor(p, dtype=torch.long),
                anchor_deg=torch.tensor(anchor_deg_np(feat, t, p)),
                Ysc=torch.tensor(np.nan_to_num(sc).reshape(len(t), -1)),
                true_deg=torch.tensor(np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0),
                n_list=int(n_list), n_valid=int(ok.sum()), val_file_sha256=vsha, backend=backend,
                validation_key_sha256=hashlib.sha256(t.astype(np.int64).tobytes() + p.astype(np.int64).tobytes()).hexdigest(),
                val_target_first=int((t[:, None] + np.array(leads)[None, :]).min()), val_target_last=int((t[:, None] + np.array(leads)[None, :]).max()))
    _PACKS[group] = pack
    log(f"  Validation bundle [{group}]: valid {pack['n_valid']}/{n_list} key, {len(leads)} leads, featurespath={backend}, key ={pack['validation_key_sha256'][:16]}…")
    return pack

def train(ax, cache, arch, seed, run_root, steps_total=16000, val_every=250, smoke=False, resume="auto", log=print):
    DEV = "cuda" if os.environ.get("PAPER_DEVICE") != "cpu" and torch.cuda.is_available() and torch.cuda.device_count() else "cpu"
    t_start = time.time()
    group = "short"
    key = f"{arch}__short__s{seed}__{C.EXP_VERSION}__{C.TARGET_MODE}" + ("__smoke" if smoke else "")
    odir = os.path.join(run_root, key.replace("×", "__")); os.makedirs(odir, exist_ok=True)
    REC_F = os.path.join(odir, "record.json"); BEST = os.path.join(odir, "best.pt"); LAST = os.path.join(odir, "last.pt")
    RECF = os.path.join(odir, "recovery.pt"); RECV = os.path.join(odir, "recovery_prev.pt")
    def atomic_torch(obj, path):
        tmp = path + ".wtmp"; torch.save(obj, tmp); os.replace(tmp, path)
    mean, std = tx.channel_stats(ax)
    build_hist = tx.make_build_hist(ax, mean, std)
    build_aux_orig, aux_chunked = tx.make_build_aux(ax)
    SLOW11 = ax["SLOW11"]
    def aux_fn(t, p): return np.concatenate([cache.gather(t, p), SLOW11[t]], axis=1)
    pack = build_val_pack(ax, group, aux_chunked, cache, "chunked", log)
    leads = pack["leads"]; maxL = max(leads); nL = len(leads)
    sel_idx = [leads.index(x) for x in C.LEADS_EVAL]                          # 1/3/6 h
    tgt_dim, out_dim = nL * 4, nL * 2
    tgtfeat = tx.make_tgtfeat(ax, leads)
    targets = make_targets_rp(ax, leads)
    feat = ax["feat"]
    tlo = 168; thi = int(ax["tr_hi"]) - maxL - 1
    assert thi + maxL <= int(ax["tr_hi"]) - 1, 'Training target extends beyond the end of 2023.'
    assert int(pack["issue_idx"].max()) + maxL <= PROTOCOL2["validation_target_last"], 'Validation target is outside the required interval.'
    lr, B, clip = hyper(arch)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); random.seed(seed)
    mdl = tx.build_model(arch, tgt_dim, out_dim).to(DEV)
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    lossf = nn.MSELoss()
    dev_inputs = {k: pack[k].to(DEV) for k in ("H", "A", "pt", "TF")}
    n_params = sum(q.numel() for q in mdl.parameters())
    ih = hashlib.sha256()
    for q in mdl.parameters(): ih.update(q.detach().cpu().numpy().tobytes())
    init_params_sha256 = ih.hexdigest()
    loss_cols = torch.tensor([c for i in sel_idx for c in (2 * i, 2 * i + 1)], device=DEV)
    log(f"[{key}] parameters {n_params:,} lr={lr} batch={B} clip={clip} target={C.TARGET_MODE} leads={C.LEADS_EVAL} device={DEV}")
    rec = {"task_key": key, "exp_version": C.EXP_VERSION, "protocol": "r2short_respersist_v1", "group": group, "arch": arch, "seed": seed,
           "target_mode": C.TARGET_MODE, "leads": C.LEADS_EVAL, "leads_model": leads, "steps_planned": steps_total, "val_every": val_every,
           "validation_batch": VAL_BATCH, "selection_rule": '1/3/6 h equal weights MAE minimum, ( Persistencedecode)',
           "batch": B, "lr": lr, "grad_clip": clip, "optimizer": "Adam", "n_params": n_params,
           "init_params_sha256": init_params_sha256, "numerics_version": "n1",
           "aux_backend": "cache", "val_backend": "chunked", "val_file_sha256": pack["val_file_sha256"], "n_val": pack["n_valid"],
           "validation_key_sha256": pack["validation_key_sha256"],
           "validation_target_first": pack["val_target_first"], "validation_target_last": pack["val_target_last"],
           "loss_leads": C.LEADS_EVAL, "train_issue_window": [tlo, thi], "train_target_max_row_allowed": int(ax["tr_hi"]) - 1,
           "cache_signature": json.load(open(C.cache_config_path(), encoding="utf-8"))["signature"],
           "code_sha256": {"r5_train.py": C.sha256_file(os.path.abspath(__file__)), "_tx_common.py": C.sha256_file(tx.__file__),
                           "feature_cache.py": C.sha256_file(os.path.join(HERE, "feature_cache.py")),
                           "validation_short.npz": pack["val_file_sha256"]},
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn_enabled": torch.backends.cudnn.enabled,
                   "cudnn_benchmark": torch.backends.cudnn.benchmark,
                   "gpu": (torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"), "numpy": np.__version__, "python": sys.version.split()[0]},
           "started": C.now(), "status": "running", "checks": [], "resumed": False, "output_dir": odir, "smoke": bool(smoke)}
    def save_rec():
        C.atomic_json(rec, REC_F)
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
                    old = json.load(io.open(REC_F, encoding="utf-8"))
                    if old.get("task_key") == key:
                        rec["checks"] = [c for c in old.get("checks", []) if int(c["step"]) <= int(ck["step"])]
                        rec["first_started"] = old.get("first_started", old.get("started"))
                        rec["init_params_sha256"] = old.get("init_params_sha256", init_params_sha256)
                        rec["train_target_max_row_observed"] = old.get("train_target_max_row_observed")
                except Exception as e:
                    log(f" (Could not read the old record. Recomputing: {e!r})")
            log(f"  Resume from step={ck['step']}")
    rec["start_step"] = start_step

    def label_ok(t, p):
        m = valid_direction_np(anchor_sc(feat, t, p))                          
        for L in leads:
            s = feat[t + L, p, 0]; c = feat[t + L, p, 1]
            m &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
        return m
    def sample(Bsz):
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
    first_batch = None
    def evaluate_here():
        mdl.eval(); N = pack["n_valid"]; bs = VAL_BATCH
        err_sum = torch.zeros(nL, dtype=torch.float64); cnt = 0
        with torch.no_grad():
            for i in range(0, N, bs):
                sl = slice(i, min(i + bs, N))
                out = mdl(dev_inputs["H"][sl], dev_inputs["A"][sl], dev_inputs["pt"][sl], dev_inputs["TF"][sl])
                o3 = out.reshape(out.shape[0], nL, 2).double().cpu()
                a = pack["anchor_deg"][sl]
                deg = (a[:, None] + torch.rad2deg(torch.atan2(o3[..., 0], o3[..., 1]))) % 360.0
                err = torch.abs((deg - pack["true_deg"][sl] + 180.0) % 360.0 - 180.0)
                err_sum += err.sum(0); cnt += err.shape[0]
        mdl.train()
        mae = (err_sum / cnt).numpy()
        score = float(np.mean([mae[i] for i in sel_idx]))
        return [float(x) for x in mae], score
    keys_all = hashlib.sha256(); keys_detail = []
    acc = {"train_loss_sum": 0.0, "steps": 0}
    max_target_row = -1
    if DEV == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    step = start_step - 1
    while step < steps_total:
        step += 1
        t, p, A, TF = sample(B)
        if first_batch is None:
            first_batch = {"t_min": int(t.min()), "t_max": int(t.max()), "max_target_row": int(t.max() + maxL),
                           "t_first4": [int(x) for x in t[:4]], "p_first4": [int(x) for x in p[:4]],
                           "anchor_valid_all": bool(valid_direction_np(anchor_sc(feat, t, p)).all())}
            assert first_batch["t_min"] >= tlo and first_batch["max_target_row"] <= int(ax["tr_hi"]) - 1
        mt = int(t.max()); max_target_row = max(max_target_row, mt + maxL)
        assert mt + maxL <= int(ax["tr_hi"]) - 1
        H = build_hist(t, p).astype(np.float32)
        if step <= KEYHASH_STEPS and step >= start_step:
            keys_detail.append({"step": step, "keys_sha256": hashlib.sha256(t.astype(np.int64).tobytes() + p.astype(np.int64).tobytes()).hexdigest(),
                                "t_first4": [int(x) for x in t[:4]], "p_first4": [int(x) for x in p[:4]]})
        keys_all.update(t.astype(np.int64).tobytes()); keys_all.update(p.astype(np.int64).tobytes())
        Y = targets(t, p)
        yT = torch.tensor(Y, device=DEV).index_select(1, loss_cols)
        opt.zero_grad()
        out = mdl(torch.tensor(H, device=DEV), torch.tensor(A, device=DEV), torch.tensor(p, dtype=torch.long, device=DEV), torch.tensor(TF, device=DEV))
        loss = lossf(out.index_select(1, loss_cols), yT)
        loss.backward()
        if not torch.isfinite(loss):
            rec["status"] = "failed_nonfinite_loss"; rec["failed_step"] = step; save_rec(); raise RuntimeError(f"loss nonfinite @ {step}")
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), clip)
        opt.step()
        if DEV == "cuda": torch.cuda.synchronize()
        acc["train_loss_sum"] += loss.item(); acc["steps"] += 1
        if step % val_every == 0 or step == steps_total:
            mae, score = evaluate_here()
            rec["checks"].append({"step": step, "mae_per_lead": [round(x, 6) for x in mae], "score_sel3_equal_mean_mae": round(score, 6),
                                  "train_loss_mean_since_last": acc["train_loss_sum"] / max(acc["steps"], 1),
                                  "batch_keys_sha256": keys_all.hexdigest(), "elapsed_s": round(time.time() - t_start, 1)})
            acc = {"train_loss_sum": 0.0, "steps": 0}
            if score < best:
                best, best_step = score, step; best_state = copy.deepcopy(mdl.state_dict()); atomic_torch(best_state, BEST)
            rec.update(best_step=best_step, best_score=best, last_step=step, last_score=score,
                       batch_keys_sha256_so_far=keys_all.hexdigest(), train_target_max_row_observed=int(max_target_row))
            if os.path.exists(RECF):
                try: os.replace(RECF, RECV)
                except OSError: pass
            atomic_torch({"model": mdl.state_dict(), "optimizer": opt.state_dict(), "step": step, "best_score": best, "best_step": best_step,
                          "task_key": key, "rng_py": random.getstate(), "rng_np": np.random.get_state(), "rng_gen": rng.bit_generator.state,
                          "torch_cpu": torch.get_rng_state(), "torch_cuda": (torch.cuda.get_rng_state_all() if DEV == "cuda" else None)}, RECF)
            save_rec()
            log(f"  [{key}] {step}/{steps_total} leadsequal weights={score:.4f} (best {best:.4f}@{best_step}) train={rec['checks'][-1]['train_loss_mean_since_last']:.4f} "
                f"per lead={[round(x, 2) for x in mae]} elapsed={rec['checks'][-1]['elapsed_s']}s")
    rec["steps_done"] = step
    rec["batch_keys_first_steps"] = keys_detail
    atomic_torch(copy.deepcopy(mdl.state_dict()), LAST)
    if best_state is None:
        best_state = copy.deepcopy(mdl.state_dict()); best_step = step; best = float("nan")
    
    m2 = tx.build_model(arch, tgt_dim, out_dim).to(DEV); m2.load_state_dict(torch.load(BEST, map_location=DEV, weights_only=True))
    saved_mdl = mdl; mdl = m2
    mae_b, score_b = evaluate_here()
    mdl = saved_mdl
    
    zero = torch.zeros(pack["anchor_deg"].shape[0], nL, 2, dtype=torch.float64); zero[..., 1] = 1.0
    zdeg = (pack["anchor_deg"][:, None] + torch.rad2deg(torch.atan2(zero[..., 0], zero[..., 1]))) % 360.0
    zero_anchor_max = float(torch.abs((zdeg - pack["anchor_deg"][:, None].expand_as(zdeg) + 180) % 360 - 180).max())
    
    pers_deg = anchor_deg_np(feat, pack["issue_idx"], pack["grid_id"])
    pers_check = float(np.abs(((pers_deg - pack["anchor_deg"].numpy() + 180) % 360) - 180).max())
    rec.update(status="done", finished=C.now(), train_seconds=round(time.time() - t_start, 1), best_step=best_step, best_score=best,
               best_reload_score=score_b, best_reload_abs_diff=abs(score_b - best), best_reload_mae_per_lead=mae_b,
               best_reload_mae_sel3=[mae_b[i] for i in sel_idx], zero_anchor_max_abs_deg=zero_anchor_max,
               persistence_readout_max_abs_deg=pers_check, first_batch_check=first_batch,
               batch_keys_sha256_all=keys_all.hexdigest(),
               train_target_last=int(rec.get("train_target_max_row_observed", max_target_row)),
               peak_gpu_MiB=(torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else None),
               checkpoints={"best": "best.pt", "last": "last.pt", "best_sha256": C.sha256_file(BEST), "last_sha256": C.sha256_file(LAST),
                            "best_path": BEST, "last_path": LAST})
    rec["reload_check_pass"] = bool(abs(score_b - best) < 1e-9)
    save_rec()
    log(f"[{key}] Complete: best leadsequal weights={best:.4f}@{best_step} Reload difference={abs(score_b - best):.2e} zero-deflection difference={zero_anchor_max:.1e} elapsed {rec['train_seconds']}s")
    del m2
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=""); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-all", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    log('Loading time axis ...')
    ax = tx.load_axis(); log(f"Time axis ready")
    cache, _ = C.get_cache()
    jobs = ([(ar, s) for ar in ARCHS for s in SEEDS] if a.run_all
            else ([(ar, 42) for ar in ARCHS] if a.smoke and not a.arch else [(a.arch, a.seed or 42)]))
    root = os.path.join(C.RUNS, "smoke" if a.smoke else "formal")
    steps = a.steps or (60 if a.smoke else 16000)
    ve = 20 if a.smoke else 250
    for ar, sd in jobs:
        odir = os.path.join(root, f"{ar}__short__s{sd}__{C.EXP_VERSION}__{C.TARGET_MODE}" + ("__smoke" if a.smoke else ""))
        rf = os.path.join(odir, "record.json")
        if os.path.exists(rf):
            try:
                r = json.load(io.open(rf, encoding="utf-8"))
                if r.get("status") == "done" and r.get("reload_check_pass"):
                    log(f"completed, skip: {r['task_key']}"); continue
            except Exception:
                pass
        train(ax, cache, ar, sd, root, steps_total=steps, val_every=ve, smoke=a.smoke,
              resume=("never" if a.smoke else "auto"), log=log)
    log('queue ')

if __name__ == "__main__":
    main()
