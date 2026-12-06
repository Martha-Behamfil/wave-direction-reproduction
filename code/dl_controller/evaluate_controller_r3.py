"""Reload controller checkpoints and score each lead through its final valid hour."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from controller_r2_pilot import HERE, ROOT, ASSETS, SHARED, WORK, check_training_record, digest, read, install_environment

DEST = HERE / 'controller_round_4/controller_full_window'
WEIGHTS = WORK / 'paired_training_full_period_M0'
LOCK = DEST.parent / "paired_training.lock"
PLAIN_EVALUATOR = "a8120668892a7c074da9c3d4db37a30c2da6d0e2c4f1b93e75f6d360e2bcf9f0"


def assignment():
    with (SHARED / "training_assignments.csv").open(encoding="utf-8-sig", newline="") as f:
        jobs = [(r["arch"], r["group"], int(r["seed"]), r["target"])
                for r in csv.DictReader(f) if r["owner"] == "controller"]
    assert len(jobs) == len(set(jobs)) == 60
    return jobs


def folder_name(arch, group, seed, target):
    tag = "r2direct" if target == "direct" else "r2resm0"
    return f"{arch}__{group}__s{seed}__{tag}_shared4096_fullM0_v2"


def prepare():
    import _tx_common as tx
    from cached_aux import combine, get_cache
    import r2_train_tx as train
    from fullwindow_v2_core import KnownTargetConditions, spatial_patches
    info = read(ASSETS / "h10_m0_overlay_provenance.json")
    assert get_cache().features == 347
    m0 = ASSETS / "m0_table.npz"
    overlay = ASSETS / "h10_m0_cols279_302_by_hour.npy"
    assert digest(m0) == info["m0_sha256"]
    assert digest(overlay) == info["coefficient_sha256"]
    coefficient = np.load(overlay,mmap_mode="r")
    predictor = tx.Predictor

    def new_predictor():
        obj = predictor()
        with np.load(m0,allow_pickle=False) as z:
            obj.M0 = dict(z)
        return obj

    tx.Predictor = new_predictor
    axis = tx.load_axis()
    assert (axis["T"],axis["n"],axis["tr_hi"],axis["te_lo"]) == (223376,563,201600,210384)
    mean,std = tx.channel_stats(axis)
    patch_ids = train.spatial_patch_table()
    origin = axis["te_lo"] - tx.CTX
    history_values = np.empty((axis["T"]-origin,axis["n"],8),dtype=np.float32)
    for channel in range(8):
        raw = axis["feat"][origin:,:,channel]
        history_values[:,:,channel] = np.nan_to_num((raw-mean[channel])/std[channel],0.)
    calendar = np.column_stack([axis[name][origin:] for name in ("CALS","CALC","HRS","HRC")])
    history_offsets = np.arange(tx.CTX)-tx.CTX

    def history(t,g):
        local = t[:,None]-origin+history_offsets
        out = np.empty((len(t),tx.CTX,12),dtype=np.float32)
        out[:,:,:8] = history_values[local,g[:,None]]
        out[:,:,8:] = calendar[local]
        return out

    rng=np.random.default_rng(20261203)
    fixture_t=rng.integers(axis["te_lo"],axis["T"],size=64)
    fixture_g=rng.integers(0,axis["n"],size=64)
    original=tx.make_build_hist(axis,mean,std)
    np.testing.assert_array_equal(history(fixture_t,fixture_g),original(fixture_t,fixture_g))

    def aux(t,g):
        x = combine(t,g,axis["SLOW11"])
        x[:,279:303] = coefficient[t]
        return x

    def spatial(t,g):
        return spatial_patches(axis["feat"],t,g,patch_ids,mean,std)

    configs = {}
    for group, leads in train.GROUPS.items():
        if group == "short":
            continue
        known = KnownTargetConditions(axis,leads)
        rng = np.random.default_rng(20261203)
        t = rng.integers(210384,223376-max(leads),size=48)
        g = rng.integers(0,563,size=48)
        np.testing.assert_array_equal(known(t,g),tx.make_tgtfeat(axis,leads)(t,g))
        configs[group] = known
    return tx,axis,aux,history,spatial,configs,info,(history_values,patch_ids,origin)


def gated_spatial_graph(model, auxiliary, spatial_history, conditions, spatial_assets, hours):
    import torch
    from spatial_graph_inference import SpatialGraph

    test_rng = np.random.default_rng(20261203)
    n = 64
    normalized,patch_ids,origin = spatial_assets
    fixtures=[]
    for center in (hours[0],hours[len(hours)//2],hours[-1]):
        t = np.maximum(hours[0], center - test_rng.integers(0,12,n))
        g = test_rng.integers(0,normalized.shape[1],n)
        a,tf = auxiliary(t,g),conditions(t,g)
        fixtures.append((t,g,a,tf))
    graph=SpatialGraph(model,normalized,patch_ids,origin,fixtures[0][2].shape[1],fixtures[0][3].shape[1])
    with torch.inference_mode():
        t,g,a,tf=fixtures[0]
        graph.capture(t,g,a,tf,spatial_history(t,g))
        max_output=0.
        for t,g,a,tf in fixtures:
            h=spatial_history(t,g)
            manual=model(*(torch.as_tensor(x,device="cuda") for x in (h,a,g,tf))).double().cpu().numpy()
            fast=graph(t,g,a,tf)
            max_output=max(max_output,float(np.max(np.abs(manual-fast))))
            np.testing.assert_array_equal(manual,fast)
    return graph,dict(n_fixture=3*n,max_raw_output_difference=max_output,bitwise_equal=True,
                      helper_sha256=digest(Path(__file__).with_name("spatial_graph_inference.py")))


def score(arch, group, seed, target, context, device, probe):
    import torch
    from r2_target import decode_deg_np
    def circular_error(prediction, observation):
        return np.abs((prediction - observation + 180) % 360 - 180)

    tx, axis, make_aux, history, spatial, condition, info, spatial_assets = context
    model_home = WEIGHTS / folder_name(arch,group,seed,target)
    record_path = model_home / "record.json"
    record = read(record_path)
    expected = next(r["digest"] for r in read(SHARED/"protocol.json")["validation"] if r["group"]==group)
    check_training_record(record,model_home,group,arch,seed,target,8000,expected)
    leads = np.asarray(record["leads"])
    n_leads = len(leads)
    full = axis["T"]
    n_grid = axis["n"]
    spatial_case = arch == "convlstm_spatial"
    chosen_history = spatial if spatial_case else history
    max_batch = 64 if spatial_case else 192
    constructor = tx.TxSpatialConvLSTM if spatial_case else lambda t,o: tx.build_model(arch,t,o)
    model = constructor(n_leads*4,n_leads*2).to(device)
    model.load_state_dict(torch.load(model_home/"best.pt",map_location=device,weights_only=True),strict=True)
    model.eval()
    t0, stop = axis["te_lo"], full-int(min(leads))
    normal_hours = np.arange(t0,stop)
    if probe:
        hours = np.unique([t0,t0+1,full-int(max(leads))-1,stop-1])
    else:
        hours = normal_hours
    totals = np.zeros((len(hours),n_leads),np.float64)
    counts = np.zeros_like(totals,dtype=np.int32)
    binding = dict(record=digest(record_path), best=record["checkpoints"]["best_sha256"],
                   overlay=info["coefficient_sha256"], m0=info["m0_sha256"],
                   evaluator=digest(Path(__file__)), device=device)
    output = DEST / f"{model_home.name}{'__probe' if probe else ''}.npz"
    cert = output.with_suffix(".json")
    progress = output.with_name(output.stem+".partial.npz")
    if cert.exists():
        saved = read(cert)
        saved_binding=dict(saved["binding"])
        if not spatial_case and saved_binding["evaluator"]==PLAIN_EVALUATOR:
            saved_binding["evaluator"]=binding["evaluator"]
        assert saved_binding == binding and saved["npz_sha256"] == digest(output)
        return saved
    compatible = {binding["evaluator"]}
    if not spatial_case:
        compatible.add(PLAIN_EVALUATOR)
    start = 0
    if progress.exists():
        with np.load(progress,allow_pickle=False) as z:
            assert str(z["weight"]) == binding["best"] and str(z["code"]) in compatible
            np.testing.assert_array_equal(z["issue_idx"],hours)
            totals,counts,start = z["err_sum"],z["cnt"],int(z["next_hour"])

    def save(path, mark):
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f,issue_idx=hours,leads=leads,cnt=counts,err_sum=totals,
                                next_hour=mark,weight=binding["best"],code=binding["evaluator"])
        temp.replace(path)

    grid0 = np.arange(n_grid)
    fast_spatial = None
    graph_check = None
    if spatial_case and device=="cuda":
        try:
            fast_spatial,graph_check=gated_spatial_graph(model,make_aux,spatial,condition[group],
                                                        spatial_assets,hours)
            print(f"{arch}/{group}/s{seed}/{target}: CUDA graph fixture bitwise equal",flush=True)
        except (RuntimeError, AssertionError) as error:
            graph_check={"bitwise_equal":False,"using_plain_inference":True,"error":repr(error)}
            torch.cuda.empty_cache()
            print("Spatial acceleration gate fell back to the original evaluator",repr(error),flush=True)
    with torch.inference_mode():
        for lo in range(start,len(hours),8):
            hi = min(lo+8,len(hours))
            t = np.repeat(hours[lo:hi],n_grid)
            g = np.tile(grid0,hi-lo)
            aux = make_aux(t,g)
            tf = condition[group](t,g)
            assert np.isfinite(aux).all() and np.isfinite(tf).all()
            mb = []
            for i in range(0,len(t),max_batch):
                s = slice(i,i+max_batch)
                if fast_spatial is not None and i+max_batch<=len(t):
                    mb.append(fast_spatial(t[s],g[s],aux[s],tf[s]))
                    continue
                h = chosen_history(t[s],g[s])
                x = model(torch.as_tensor(h,device=device),
                          torch.as_tensor(aux[s],device=device),
                          torch.as_tensor(g[s],device=device),
                          torch.as_tensor(tf[s],device=device))
                mb.append(x.double().cpu().numpy())
            raw = np.concatenate(mb).reshape(len(t),n_leads,2)
            assert np.isfinite(raw).all() and np.all(np.any(raw!=0,axis=2))
            m0 = np.degrees(np.arctan2(tf[:,0::4].astype(float),tf[:,1::4].astype(float)))%360.
            degrees = decode_deg_np(raw,m0,target)
            for j,lead in enumerate(leads):
                inside = np.flatnonzero(t+lead<full)
                if not len(inside):
                    continue
                sc = axis["feat"][t[inside]+lead,g[inside],:2].astype(float)
                ok = np.isfinite(sc).all(axis=1) & np.any(sc!=0,axis=1)
                inside = inside[ok]
                y = np.degrees(np.arctan2(sc[ok,0],sc[ok,1]))%360.
                bin_id = inside//n_grid
                counts[lo:hi,j] = np.bincount(bin_id,minlength=hi-lo)
                totals[lo:hi,j] = np.bincount(bin_id,weights=circular_error(degrees[inside,j],y),
                                             minlength=hi-lo)
            if hi%256 == 0:
                save(progress,hi)
            if hi%1024 == 0 or hi==len(hours):
                print(f"{arch}/{group}/s{seed}/{target}: scored {hi}/{len(hours)} hours",flush=True)
    assert np.all(totals[counts==0]==0)
    assert np.all(counts[hours[:,None]+leads[None,:]>=full]==0)
    if probe:
        assert np.all(counts.sum(0)>0)
    else:
        assert np.array_equal(np.count_nonzero(counts,axis=0),full-leads-t0)
    save(output,len(hours))
    saved = dict(binding=binding, npz_sha256=digest(output), arch=arch, group=group, seed=seed,
                 target=target, n_by_lead=counts.sum(0).tolist(), leads=leads.tolist(),
                 mae_by_lead=(totals.sum(0)/counts.sum(0)).tolist(), complete=not probe)
    if graph_check is not None:
        saved["spatial_graph_gate"] = graph_check
    temp = cert.with_suffix(".tmp")
    temp.write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(cert)
    return saved


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--wait", action="store_true")
    cli.add_argument("--follow", action="store_true",
                     help="Score completed non-spatial runs while the training queue is active.")
    args = cli.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = assignment()
    if args.probe:
        jobs = [("gru","long",42,"residual_m0")]
    elif args.wait:
        while LOCK.exists() or len(list(WEIGHTS.glob("pair_acceptance*.json"))) < 30:
            print("Waiting for the 30 controller training pairs",flush=True)
            time.sleep(30)
    assert args.probe or args.follow or (not LOCK.exists() and len(list(WEIGHTS.glob("pair_acceptance*.json")))==30)
    install_environment()
    import torch
    torch.set_num_threads(2)
    device = "cpu" if args.probe else "cuda"
    assert args.probe or torch.cuda.is_available()
    if args.follow:
        torch.cuda.set_per_process_memory_fraction(0.28)
    context = prepare()
    if not args.follow:
        for job in jobs:
            score(*job,context,device,args.probe)
        return

    jobs.sort(key=lambda x: (x[0]=="convlstm_spatial",x[3]=="residual_m0",x[1],x[2],x[0]))
    failure = {}
    while jobs:
        processed = []
        for job in jobs:
            if job[0]=="convlstm_spatial" and LOCK.exists():
                continue
            folder = WEIGHTS / folder_name(*job)
            record = folder / "record.json"
            try:
                info = read(record)
            except (FileNotFoundError,json.JSONDecodeError):
                continue
            if info.get("steps_run_this_process")!=8000 or not (folder/"best.pt").exists():
                continue
            try:
                print(f"Scoring {job} from its completed best checkpoint",flush=True)
                score(*job,context,device,False)
            except Exception as e:
                import traceback
                traceback.print_exc()
                failure[folder.name]=repr(e)
                (DEST/"follow_failures.json").write_text(json.dumps(failure,indent=2),encoding="utf-8")
            processed.append(job)
        jobs=[job for job in jobs if job not in processed]
        if jobs and not processed:
            print(f"Waiting for {len(jobs)} unfinished assignments",flush=True)
            time.sleep(30)
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
