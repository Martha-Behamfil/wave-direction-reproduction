"""Read-only review follow-up using the frozen evaluation artifacts."""
from collections import defaultdict
from pathlib import Path
from datetime import datetime
import argparse
import json
import math
import os
import sys
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from finalize_r2_compute import (LONG, LONG_BASE, TASK, START, END, OUT, accepted_local,
                                 add, read_json)
from recalculate_frozen_statistics import (bootstrap_family, load_buoys, load_ecmwf,
                                            load_west_reference, source_digest, write_csv)

PLAN=read_json(HERE/'block_length_verification_protocol.json')


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def stamp(phase,**fields):
    atomic_json(HERE/"state.json",{"pid":os.getpid(),"updated":now(),"phase":phase,**fields})
    print(f"{now()} {phase} {fields}",flush=True)


def load_new_scs(rows,sources):
    series={}
    for path,record in accepted_local():
        f=path.with_suffix(".npz")
        assert source_digest(f)==record["npz_sha256"]
        sources.append(f)
        with np.load(f,allow_pickle=False) as z:
            for index,lead in enumerate(z["leads"]):
                size=END-int(lead)-START
                key=(record["arch"],int(lead),record["seed"],record["target"])
                assert key not in series
                series[key]=(z["issue_idx"][:size],z["cnt"][:size,index],z["err_sum"][:size,index])
    for path in sorted(TASK.glob("*.npz")):
        arch,group,seed,_,mode=path.stem.split("__")
        sources.append(path)
        with np.load(path,allow_pickle=False) as z:
            for lead in (LONG[:-1] if group=="long" else LONG[-1:]):
                key=(arch,lead,int(seed[1:]),mode)
                assert key not in series
                series[key]=tuple(z[f"L{lead}_{name}"] for name in ("issue_idx","n_by_issue","error_total"))
    arches=sorted({key[0] for key in series})
    assert len(arches)==10 and len(series)==420
    for lead in LONG:
        path=LONG_BASE/f"L{lead}_sufficient.npz"
        sources.append(path)
        with np.load(path,allow_pickle=False) as z:
            t,n=z["issue_idx"],z["n_by_issue"]
            method={k:z["error_by_issue"][:,i] for i,k in enumerate(z["methods"])}
        np.testing.assert_array_equal(t,np.arange(START,END-lead))
        for ref in ("m0","season3"):
            add(rows,"SCS_R2_fullM0_climatology14",lead,"ALL",ref,t,n,method["slow11"],method[ref])
        for arch in arches:
            errors={}
            for target in ("direct","residual_m0"):
                values=[]
                for seed in (42,43,44):
                    tt,nn,ee=series[arch,lead,seed,target]
                    np.testing.assert_array_equal(tt,t)
                    np.testing.assert_array_equal(nn,n)
                    values.append(ee)
                errors[target]=np.mean(values,axis=0)
            direct,residual=errors["direct"],errors["residual_m0"]
            settings=(("proposed_vs_residual_70",method["slow11"],residual,"residual_m0"),
                      ("proposed_vs_direct_70",method["slow11"],direct,"direct"),
                      ("residual_vs_direct_70",residual,direct,"direct"),
                      ("residual_vs_m0_70",residual,method["m0"],"m0"))
            for family,a,b,ref in settings:
                add(rows,"SCS_R2_"+family,lead,arch,ref,t,n,a,b)


def daily(row):
    length=math.ceil(row["exposure_hours"]/24)
    n=np.bincount(row["keys"]//24,weights=row["counts"],minlength=length)
    s=np.bincount(row["keys"]//24,weights=row["sums"],minlength=length)
    influence=np.where(n>0,s-row["difference_deg"]*n,np.nan)
    return s,n,influence


def identity(row):
    return {key:row[key] for key in ("family","lead_h","group","reference")}


def acf(row):
    _,n,series=daily(row)
    result=[]
    quiet=[]
    for lag in range(1,PLAN["acf_max_lag_days"]+1):
        valid=np.isfinite(series[:-lag]) & np.isfinite(series[lag:])
        x,y=series[:-lag][valid],series[lag:][valid]
        m=len(x)
        corr=float(np.corrcoef(x,y)[0,1]) if m>=3 and min(x.std(),y.std())>0 else math.nan
        band=PLAN["acf_screen_multiplier"]/math.sqrt(m) if m else math.nan
        quiet.append(m>=PLAN["minimum_lag_pairs"] and abs(corr)<=band)
        result.append({**identity(row),"calendar_days":len(n),"days_with_pairs":int(np.count_nonzero(n)),
                       "lag_days":lag,"lag_pairs":m,"acf":corr,"heuristic_band":band})
    k=PLAN["quiet_run"]
    stable=next((i+1 for i in range(len(quiet)-k+1) if all(quiet[i:i+k])),None)
    return result,stable


def adequate_blocks(row,days):
    _,n,_=daily(row)
    return len(np.unique(np.flatnonzero(n>0)//days))


def suggest(rows,quiet):
    focal=[(row,value) for row,value in zip(rows,quiet)
           if row["family"].startswith("SCS") or row["group"]=="ALL"]
    lags=[v or PLAN["acf_max_lag_days"] for _,v in focal]
    scale=float(np.quantile(lags,.9))
    demand=math.ceil(2*scale)
    candidate=next((b for b in PLAN["block_candidates_days"] if b>=demand),None)
    minimum=min(adequate_blocks(r,candidate) for r,_ in focal) if candidate is not None else None
    usable=candidate if candidate is not None and minimum>=12 else None
    return {"diagnostic_rows":len(focal),"unresolved_correlation_scales":sum(v is None for _,v in focal),
            "quiet_lag_p90_days":scale,"requested_minimum_days":demand,"candidate_days":candidate,
            "fewest_focal_nonempty_blocks":minimum,"supported_primary_days_by_rule":usable}


def leave_one(row,days):
    num=np.bincount(row["keys"]//(24*days),weights=row["sums"])
    denom=np.bincount(row["keys"]//(24*days),weights=row["counts"],minlength=len(num))
    keep=denom>0
    loo=(num.sum()-num[keep])/(denom.sum()-denom[keep])
    return {"nonempty_blocks":int(keep.sum()),"min_deg":float(loo.min()),"max_deg":float(loo.max()),
            "remaining_same_sign":bool(np.all(np.sign(loo)==np.sign(row["difference_deg"])))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replicates",type=int,default=PLAN["bootstrap_replicates"])
    args=parser.parse_args()
    assert args.replicates==PLAN["bootstrap_replicates"]
    stamp("loading_frozen_inputs")
    rows,sources=[],[]
    load_new_scs(rows,sources)
    for loader in (load_west_reference,load_buoys,load_ecmwf):
        loader(rows,sources)
    families=defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    sizes=sorted(len(r) for r in families.values())
    assert sizes==[14,14,70,70,70,70,84,120]
    selected={}
    full_acf=[]
    for name,items in sorted(families.items()):
        curves,lags=zip(*(acf(row) for row in items))
        for curve,lag in zip(curves,lags):
            full_acf.extend({**r,"first_quiet_run_start_days":lag} for r in curve)
        selected[name]=suggest(items,lags)
    write_csv(HERE/'daily_lag_acf.csv',full_acf)
    atomic_json(HERE/'block_length_diagnostics.json',selected)
    atomic_json(HERE/'statistical_input_sha256.json',{
        str(p.relative_to(ROOT.parent)):source_digest(p) for p in sorted(set(sources))
    })
    stamp("refitting_paired_inference",families=len(families),acf_rows=len(full_acf))
    complete=[]
    for name,items in sorted(families.items()):
        # Keep historic 7/14/28-day estimates in the version-locked evidence.
        # Recompute the full family at the independently selected block length
        # (including when it coincides with an old sensitivity setting).
        days=selected[name]["supported_primary_days_by_rule"]
        if days is None:
            continue
        seed=20261203 if name.startswith("SCS") else 20261201
        fresh=bootstrap_family(items,days,args.replicates,seed)
        for result in fresh:
            result["selected_primary_days"]=days
            complete.append(result)
    if complete:
        write_csv(HERE/'block_rule_full_family_replay.csv',complete)
    target=next(r for r in families["West_ECMWF_120"]
                if r["lead_h"]==360 and r["reference"]=="ECMWF" and r["group"]=="ALL")
    final_dates={b:leave_one(target,b) for b in PLAN["legacy_sensitivity_days"]}
    atomic_json(HERE/'ecmwf_360h_leave_one_block_out.json',{
        "point_deg":target["difference_deg"],"pairs":target["n"],
        "leave_one_block":final_dates,
        "summary":'Leave-one-block-out results diagnose the direction of the effect only.'
    })
    stamp("accepted_control_statistics",families=len(families),selected_families=sum(
          v["supported_primary_days_by_rule"] is not None for v in selected.values()),
          recomputed_rows=len(complete),acf_rows=len(full_acf),
          waiting_for='worker_short_lead_nine_run_acceptance')


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        stamp("failed",error=str(error),traceback=traceback.format_exc())
        raise
