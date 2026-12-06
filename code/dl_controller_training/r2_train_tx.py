# -*- coding: utf-8 -*-
'R2 train tx.'













import sys, os, time, json, copy, random, hashlib, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import torch
import torch.nn as nn

R1 = os.environ["OE_RUN_DIR"]
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R1); sys.path.insert(0, os.path.join(R1, "_evalv2_tool")); sys.path.insert(0, CODE)
os.chdir(R1)
from _tx_common import (load_axis, channel_stats, make_build_hist, make_build_aux, make_tgtfeat, build_model,
                        TxSpatialConvLSTM, NORM_SPEC, CTX)
from _val_lists import load_list
from fullwindow_v2_core import spatial_patches
from r2_target import make_m0_deg, make_targets_r2, abs_sc_torch, decode_deg_torch, circ_err, MODES

GROUPS = {"short": [1, 3, 6, 12, 24, 48, 72], "long": [120, 168, 240, 360, 540, 720], "180d": [4320]}
ARCHS = ["lstm", "gru", "tcn", "itrans", "patchtst", "bilstm", "dlinear", "autoformer", "timesnet", "convlstm_spatial"]
EXP_VERSION = {"direct": "r2direct_shared4096_fullM0_v2", "residual_m0": "r2resm0_shared4096_fullM0_v2"}

class HardStop(Exception):
    pass

def task_key(group, arch, seed, target):
    return f"{arch}×{group}×s{seed}×{EXP_VERSION[target]}"

def safe(key):
    return key.replace("×", "__").replace(" ", "_")

def stem_of(g, a, s):
    'Stem of.'

    if a == "convlstm_spatial":
        return {"short": "short_tx_convlstm", "long": "long_tx_convlstm", "180d": "l180d_convlstm"}[g] + f"_s{s}"
    if g == "short":
        base = {"lstm": "short_tx_lstm", "gru": "short_tx_gru", "tcn": "tcn_tx", "itrans": "itrans_tx", "patchtst": "patchtst_tx",
                "bilstm": "short_tx_bilstm", "dlinear": "short_tx_dlinear", "autoformer": "short_tx_autoformer", "timesnet": "short_tx_timesnet"}[a]
        return f"{base}_s{s}"
    if g == "long":
        return f"long_tx_{a}_s{s}"
    return f"l180d_{a}_s{s}_v2" if a in ("lstm", "gru", "tcn", "itrans", "patchtst", "bilstm", "dlinear") else f"l180d_{a}_s{s}"

def hyper(arch):
    'Hyper.'
    if arch in ("itrans", "patchtst", "autoformer", "timesnet"):
        return 5e-4, 96, (1.0 if arch == "itrans" else None)
    if arch == "convlstm_spatial":
        return 1e-3, 64, None
    return 1e-3, 128, None

def spatial_patch_table():
    'Spatial patch table.'
    gm = np.load(os.path.join(CODE, "../../configs/scs_axis/grid_mapping.npz"))
    Hg, Wg = int(gm["H"]), int(gm["W"])
    PR, PC = gm["pt_to_row"].astype(int), gm["pt_to_col"].astype(int)
    rc2pt = {(PR[i], PC[i]): i for i in range(len(PR))}
    PATCH, HALF = 7, 3
    PIDS = np.full((563, PATCH, PATCH), -1, dtype=int)
    for pt in range(563):
        for di in range(-HALF, HALF + 1):
            for dj in range(-HALF, HALF + 1):
                r = max(0, min(Hg - 1, PR[pt] + di)); c = max(0, min(Wg - 1, PC[pt] + dj))
                PIDS[pt, di + HALF, dj + HALF] = rc2pt.get((r, c), -1)
    return PIDS

_VAL_CACHE = {}
def build_val(ax, group, spatial, m0_deg):
    'Build val.'
    key = (group, spatial)
    if key in _VAL_CACHE:
        return _VAL_CACHE[key]
    leads = GROUPS[group]
    vz, vmeta = load_list(group)
    va, vp, vok = vz["issue_idx"], vz["grid_id"], vz["valid"]
    mean, std = channel_stats(ax)
    _, build_aux_chunked = make_build_aux(ax)
    tgtfeat = make_tgtfeat(ax, leads)
    vA = build_aux_chunked(va.astype(np.int64), vp).astype(np.float32)
    vTF = tgtfeat(va.astype(np.int64), vp)
    ok = vok & np.isfinite(vA).all(axis=1) & np.isfinite(vTF).all(axis=1)
    
    for L in leads:
        s = ax["feat"][va + L, vp, 0]; c = ax["feat"][va + L, vp, 1]
        ok &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
    v = dict(va=va[ok], vp=vp[ok], digest=vmeta["digest"], window=vmeta["window"], n_list=int(len(va)), n_valid=int(ok.sum()))
    v["vA"] = vA[ok]; v["vTF"] = vTF[ok]
    v["vH"] = (spatial_patches(ax["feat"], v["va"], v["vp"], spatial_patch_table(), mean, std, context=CTX) if spatial
               else make_build_hist(ax, mean, std)(v["va"], v["vp"]))
    sc = np.asarray(ax["feat"][v["va"][:, None] + np.array(leads)[None, :], v["vp"][:, None], 0:2], dtype=np.float32)   # (N,nL,2)
    v["vYsc"] = np.nan_to_num(sc).reshape(len(v["va"]), -1)                                 
    v["vM0"] = np.stack([m0_deg(v["va"] + L, v["vp"]) for L in leads], axis=1)                                      # (N,nL) float64
    v["vTrueDeg"] = (np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0)
    v["val_target_rows"] = [int((v["va"] + min(leads)).min()), int((v["va"] + max(leads)).max())]
    _VAL_CACHE[key] = v
    return v

def train_one(ax, group, arch, seed, target, steps_total, val_every, out_root, log, resume=None, hard_stop_at=None):
    assert target in MODES and arch in ARCHS and group in GROUPS
    leads = GROUPS[group]; maxL = max(leads)
    spatial = (arch == "convlstm_spatial")
    key = task_key(group, arch, seed, target)
    odir = os.path.join(out_root, safe(key)); os.makedirs(odir, exist_ok=True)
    REC = os.path.join(odir, "recovery.pt"); REC_PREV = os.path.join(odir, "recovery_prev.pt"); BESTF = os.path.join(odir, "best_tmp.pt")
    def atomic_save(obj, path):
        tmp = path + ".wtmp"; torch.save(obj, tmp); os.replace(tmp, path)

    T, n, tr_hi, te_lo = ax["T"], ax["n"], ax["tr_hi"], ax["te_lo"]
    rng = np.random.default_rng(seed); torch.manual_seed(seed); random.seed(seed)
    DEV = "cuda" if (torch.cuda.is_available() and os.environ.get("R2_FORCE_CPU") != "1") else "cpu"
    mean, std = channel_stats(ax)
    build_hist = make_build_hist(ax, mean, std)
    build_aux, _ = make_build_aux(ax)
    tgtfeat = make_tgtfeat(ax, leads)
    m0_deg = make_m0_deg(ax)
    targets = make_targets_r2(ax, leads, target, m0_deg)
    tlo = (169 if spatial else 168); thi = tr_hi - maxL - 1
    assert thi + maxL <= tr_hi - 1, 'Training target extends beyond the end of 2023.'
    tgt_dim = len(leads) * 4; out_dim = len(leads) * 2
    v = build_val(ax, group, spatial, m0_deg)
    log(f"Fixed validation list [{group}] digest={v['digest']} valid{v['n_valid']}/{v['n_list']} window:{v['window']} "
        f"Validationtarget range[{v['val_target_rows'][0]},{v['val_target_rows'][1]}] (2024year=[{tr_hi},{te_lo - 1}])")
    assert v['val_target_rows'][0] >= tr_hi and v['val_target_rows'][1] <= te_lo - 1, 'Validation target is not in 2024.'

    mdl = (TxSpatialConvLSTM(tgt_dim, out_dim) if spatial else build_model(arch, tgt_dim, out_dim)).to(DEV)
    lr, B, clip = hyper(arch)
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    lossf = nn.MSELoss()
    n_params = sum(p_.numel() for p_ in mdl.parameters())
    log(f" key: {key} | parameter count {n_params:,} lr={lr} batch={B} clip={clip}")
    log(f"Trainingissue[{tlo},{thi}] target conditions{tgt_dim}output dimensions{out_dim}dimensions | targetmode={target} status: {NORM_SPEC}")

    PIDS = spatial_patch_table() if spatial else None
    def hist_of(t, pt):
        if spatial:
            return spatial_patches(ax["feat"], np.asarray(t), np.asarray(pt), PIDS, mean, std, context=CTX)
        return build_hist(t, pt)
    def label_ok(t, pt):
        m = np.ones(len(t), bool)
        for L in leads:
            s = ax["feat"][t + L, pt, 0]; c = ax["feat"][t + L, pt, 1]
            m &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
        return m
    def sample(Bsz):
        for _ in range(30):
            anchor = rng.integers(tlo + 72, thi - 72)
            t = anchor + rng.integers(-72, 73, size=Bsz * 2)
            t = np.clip(t, tlo, thi)
            pt = rng.integers(0, n, size=Bsz * 2)
            A = build_aux(t, pt); TF = tgtfeat(t, pt)
            ok = (np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & label_ok(t, pt))
            if ok.sum() >= Bsz:
                t_ok = t[ok][:Bsz]; pt_ok = pt[ok][:Bsz]
                return (hist_of(t_ok, pt_ok).astype(np.float32), A[ok][:Bsz].astype(np.float32), pt_ok, t_ok, TF[ok][:Bsz])
        raise RuntimeError('Sampling failed')

    
    start_step = 1; best_loss = 1e9; best_state = None; best_step = None; last_loss = None; resumed = False
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=DEV, weights_only=False)
        assert ck.get("target_mode") == target and ck.get("task_key") == key, 'The recovery checkpoint target mode or run key differs from this invocation.'
        mdl.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"] + 1; best_loss = ck["best_loss"]; best_step = ck["best_step"]
        best_state = {k_: v_.cpu() for k_, v_ in ck["model_best"].items()}; last_loss = ck.get("last_loss")
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); rng.bit_generator.state = ck["rng_gen"]
        torch.set_rng_state(ck["torch_cpu"].cpu())
        if torch.cuda.is_available() and ck.get("torch_cuda") is not None:
            try: torch.cuda.set_rng_state_all([s.cpu() for s in ck["torch_cuda"]])
            except Exception: pass
        resumed = True
        log(f"Resume at step={ck['step']} best@{best_step}={best_loss:.4f} (all state restored)")
    elif resume:
        log(f"!! resume_blocked: the specified recovery file does not exist {resume}"); raise SystemExit(8)

    def validate(model):
        model.eval()
        all_mae = torch.zeros(len(leads), dtype=torch.float64, device=DEV)
        min_norm = float("inf")
        with torch.no_grad():
            for i in range(0, len(v["va"]), 128):
                s = slice(i, i + 128)
                out = model(torch.as_tensor(v["vH"][s], device=DEV),
                            torch.as_tensor(v["vA"][s], device=DEV),
                            torch.as_tensor(v["vp"][s], dtype=torch.long, device=DEV),
                            torch.as_tensor(v["vTF"][s], device=DEV))
                pred = out.double().reshape(-1, len(leads), 2)
                base = torch.as_tensor(v["vM0"][s], device=DEV)
                angle = decode_deg_torch(pred, base, target)
                truth = torch.as_tensor(v["vTrueDeg"][s], device=DEV)
                assert torch.isfinite(angle).all()
                min_norm = min(min_norm, float(torch.linalg.vector_norm(pred, dim=-1).min()))
                all_mae += circ_err(angle, truth).sum(0)
        model.train()
        mae = all_mae / len(v["va"])
        return float(mae.mean()), mae.tolist(), (len(v["va"]), 2 * len(leads)), min_norm

    if DEV == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    seg = {"data": 0.0, "fwd_bwd": 0.0, "val": 0.0, "save": 0.0, "steps_timed": 0, "t_wall_loop": 0.0}
    _pc = time.perf_counter; _wall0 = _pc()
    max_target_row, max_issue_row, n_sampled, first_keys, first_targets, hard_stopped_at = -1, -1, 0, None, None, None
    _kh = hashlib.sha256(); n_keyed = 0
    _TRACE = ([] if os.environ.get("R2_TRACE") == "1" else None)
    hist_val = []
    spatial_training_graph = None
    step = start_step - 1
    while step < steps_total:
        step += 1
        _t0 = _pc()
        H, A, pt, t, TF = sample(B)
        yt = torch.tensor(targets(t, pt), device=DEV)
        if DEV == "cuda": torch.cuda.synchronize()
        _t1 = _pc(); seg["data"] += _t1 - _t0
        mt = int(t.max()); max_issue_row = max(max_issue_row, mt); max_target_row = max(max_target_row, mt + maxL)
        assert mt + maxL <= tr_hi - 1, 'Training target extends beyond the end of 2023.'
        n_sampled += len(t)
        if n_keyed < 5:                       
            _kh.update(np.asarray(t, dtype=np.int64).tobytes()); _kh.update(np.asarray(pt, dtype=np.int64).tobytes()); n_keyed += 1
        if _TRACE is not None:                
            _TRACE.append({"step": step, "phase": "after_sample",
                           "keys": hashlib.sha256(np.asarray(t, dtype=np.int64).tobytes() + np.asarray(pt, dtype=np.int64).tobytes()).hexdigest()[:12],
                           "rng_np": hashlib.sha256(repr(rng.bit_generator.state).encode()).hexdigest()[:12],
                           "rng_torch_cpu": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:12],
                           "rng_torch_cuda": (hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()[:12] if DEV == "cuda" else ""),
                           "wsum": float(sum(float(v_.abs().sum()) for v_ in mdl.parameters()))})
        if first_keys is None:
            first_keys = {"issue_idx": [int(x) for x in t[:3]], "grid_id": [int(x) for x in pt[:3]],
                          "target_row_max": int(t.max() + maxL)}
            first_targets = {"issue_idx": int(t[0]), "grid_id": int(pt[0]), "y": [float(x) for x in yt[0].cpu().reshape(-1)[:2 * len(leads)]]}
        if spatial and DEV == "cuda":
            from spatial_graph_inference import SpatialTrainingGraph
            sample_inputs = (torch.tensor(H, device=DEV), torch.tensor(A, device=DEV),
                             torch.tensor(pt, dtype=torch.long, device=DEV), torch.tensor(TF, device=DEV))
            if spatial_training_graph is None:
                spatial_training_graph = SpatialTrainingGraph(mdl, lossf, sample_inputs, yt)
                log("FP32 spatial graph enabled; inputs, validation, and Adam unchanged")
            loss = spatial_training_graph(sample_inputs, yt)
        else:
            opt.zero_grad()
            loss = lossf(mdl(torch.tensor(H, device=DEV), torch.tensor(A, device=DEV),
                             torch.tensor(pt, dtype=torch.long, device=DEV), torch.tensor(TF, device=DEV)), yt)
            loss.backward()
        if not torch.isfinite(loss):
            log(f"  STOP: step={step} loss nonfinite"); raise SystemExit(9)
        if not all(torch.isfinite(p_.grad).all() if p_.grad is not None else True for p_ in mdl.parameters()):
            log(f"  STOP: step={step} grad nonfinite"); raise SystemExit(9)
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), clip)
        opt.step()
        if DEV == "cuda": torch.cuda.synchronize()
        _t2 = _pc(); seg["fwd_bwd"] += _t2 - _t1; seg["steps_timed"] += 1
        if step % val_every == 0 or step == steps_total:
            _tv0 = _pc()
            vl, mae, oshape, rnorm = validate(mdl)
            if DEV == "cuda": torch.cuda.synchronize()
            _ts0 = _pc(); seg["val"] += _ts0 - _tv0
            last_loss = vl
            hist_val.append(dict(step=step, train_loss=float(loss.item()), val_loss=vl, val_circ_mae_per_lead=mae, output_norm_min=rnorm, output_shape=list(oshape)))
            if vl < best_loss:
                best_loss = vl; best_step = step; best_state = copy.deepcopy(mdl.state_dict()); atomic_save(best_state, BESTF)
            if os.path.exists(REC):
                try: os.replace(REC, REC_PREV)
                except OSError: pass
            atomic_save({"model": mdl.state_dict(), "optimizer": opt.state_dict(), "step": step, "best_step": best_step,
                         "best_loss": best_loss, "last_loss": last_loss,
                         "model_best": best_state if best_state is not None else mdl.state_dict(),
                         "selection_rule": "r2_shared_4096_fullM0_v2: macro average of validation circular MAE", "val_digest": v["digest"],
                         "norm_spec": NORM_SPEC, "task_key": key, "target_mode": target, "exp_version": EXP_VERSION[target],
                         "group": group, "arch": arch, "seed": seed, "leads": leads, "steps_total": steps_total,
                         "rng_py": random.getstate(), "rng_np": np.random.get_state(), "rng_gen": rng.bit_generator.state,
                         "torch_cpu": torch.get_rng_state(),
                         "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, REC)
            seg["save"] += _pc() - _ts0
            log(f"  [{arch} s{seed} {target}] {step}/{steps_total} train {loss.item():.4f} val {vl:.4f} best {best_loss:.4f}@{best_step} "
                f" MAE(per lead)={[round(x, 2) for x in mae]}")
        if hard_stop_at is not None and step >= int(hard_stop_at):
            hard_stopped_at = step
            log(f"✋ Controlled stop at step={step} (Recovery checkpoint saved and retained)"); break
    seg["t_wall_loop"] = _pc() - _wall0
    last_state = copy.deepcopy(mdl.state_dict())
    if best_state is None:
        best_state, best_loss, best_step = last_state, last_loss, step
    peak = (torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == "cuda" else None)
    rec = {"task_key": key, "target_mode": target, "exp_version": EXP_VERSION[target], "group": group, "arch": arch, "seed": seed,
           "leads": leads, "steps_total": steps_total, "steps_run_this_process": seg["steps_timed"], "resumed_from_step": start_step - 1,
           "hard_stopped_at": hard_stopped_at, "val_every": val_every, "batch": B, "lr": lr, "grad_clip": clip, "n_params": n_params,
           "optimizer": "Adam", "loss": 'MSE(Trainingtarget)', "selection_rule": "r2_shared_4096_fullM0_v2: macro average of validation circular MAE",
           "val_digest": v["digest"], "n_val": v["n_valid"], "val_list_window": v["window"], "val_target_rows": v["val_target_rows"],
           "best_step": best_step, "val_best_loss": best_loss, "val_last_loss": last_loss, "val_history": hist_val,
           "train_issue_window": [tlo, thi], "train_target_max_row_allowed": int(tr_hi - 1),
           "train_target_max_row_observed": int(max_target_row), "train_issue_max_row_observed": int(max_issue_row),
           "n_train_samples": int(n_sampled), "first_batch": first_keys,
           "first_batch_targets_y0": first_targets, "first5_batches_keys_sha256": _kh.hexdigest(),
           "m0_val_circ_mae_per_lead": [float(x) for x in np.abs((v["vM0"] - v["vTrueDeg"] + 180.0) % 360.0 - 180.0).mean(0)],
           "device": DEV, "peak_gpu_MiB": peak, "timing": {k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in seg.items()},
           "output_dir": odir, "trace": _TRACE, "code": {"r2_train_tx.py": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                                        "r2_target.py": hashlib.sha256(open(os.path.join(CODE, "r2_target.py"), "rb").read()).hexdigest(),
                                        "_tx_common.py": hashlib.sha256(open(sys.modules["_tx_common"].__file__, "rb").read()).hexdigest()}}
    if hard_stopped_at is None:
        torch.save(best_state, os.path.join(odir, "best.pt")); torch.save(last_state, os.path.join(odir, "last.pt"))
        rec["checkpoints"] = {"best": "best.pt", "last": "last.pt", "best_sha256": hashlib.sha256(open(os.path.join(odir, "best.pt"), "rb").read()).hexdigest()}
        mdl.load_state_dict(best_state)          
    json.dump(rec, open(os.path.join(odir, "record.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return {"record": rec, "model_best": mdl, "best_state": {k_: v_.cpu() for k_, v_ in best_state.items()},
            "last_state": {k_: v_.cpu() for k_, v_ in last_state.items()}, "val": v, "m0_deg": m0_deg, "hard_stopped_at": hard_stopped_at}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True, choices=list(GROUPS)); ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--target", required=True, choices=list(MODES))
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--val-every", type=int, default=250)
    a = ap.parse_args()
    out_root = os.environ.get("R2_OUT") or os.path.join(os.path.dirname(CODE), "runs")
    T0 = time.time()
    def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
    log(f"=== Unified second-revision training entry {task_key(a.group, a.arch, a.seed, a.target)} steps={a.steps} val_every={a.val_every} ===")
    ax = load_axis(); log('Time axis ready')
    try:
        r = train_one(ax, a.group, a.arch, a.seed, a.target, a.steps, a.val_every, out_root, log,
                      resume=os.environ.get("RESUME", "") or None, hard_stop_at=os.environ.get("HARD_STOP_AT") or None)
    except HardStop:
        sys.exit(9)
    log(f"Complete: best={r['record']['val_best_loss']:.4f}@{r['record']['best_step']} peak GPU memory={r['record']['peak_gpu_MiB']}MiB")

if __name__ == "__main__":
    main()
