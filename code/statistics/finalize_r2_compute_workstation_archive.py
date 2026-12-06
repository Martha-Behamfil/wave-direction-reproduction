"""Accept all frozen evaluations and regenerate the R2 paired-statistics tables."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from accept_round4_evidence import OUT, R4, ROOT, SIX, START, END, read_json, write_json
from recalculate_frozen_statistics import (add_compare, bootstrap_family, circular_error,
                                          daily_dependence, source_digest, write_csv)

LONG = (120,168,240,360,540,720,4320)
SHORT = (1,3,6,12,24,48,72)
EARLIER = ROOT / 'worker_round_1_acceptance/T1_short_lead_comparison'
LONG_BASE = ROOT / 'controller_round_3/M0_2001-2023/long_forecasts'
OLD = ROOT.parent / "_control_training/full140_window_statistics_autocorrfix_v1_20261105"
TASK = OUT / 'worker_full_window_60_runs'
LOCAL = OUT / 'controller_full_window'
PAIR = ROOT / 'controller_round_2/paired_training_full_period_M0'
WIND6 = OUT / '6h_final_historical_wind_sensitivity'
B = 200_000
SEED = 20261203
DAYS = (7,14,28)


def add(rows,family,lead,architecture,reference,t,n,a,b,old_p=float("nan"),end=None):
    point = (a.sum()-b.sum())/n.sum()
    add_compare(rows,family,lead,architecture,reference,point,old_p,t,n,a,b,START,
                END-lead-1 if end is None else end)


def stats(path, rows):
    result = [item for days in DAYS for item in bootstrap_family(rows,days,B,SEED)]
    write_csv(path,result)
    return result


def proposed(lead):
    if lead in (1,3):
        path = OLD / f"L{lead}_paired_totals.npz"
        with np.load(path,allow_pickle=False) as z:
            return path,z["issue_idx"],z["n_by_issue"],z["proposed_error_total"]
    if lead==6:
        path = SIX / "full/full_test_sufficient.npz"
        with np.load(path,allow_pickle=False) as z:
            return path,z["issue_idx"],z["n_by_issue"],z["final_error_total"]
    if lead<120:
        path = ROOT/'worker_round_3_acceptance/out/A3_ablation'/f"R3_test_perissue_L{lead}.npz"
        with np.load(path,allow_pickle=False) as z:
            col = list(z["arms"]).index("full")
            return path,z["issue_idx"],z["n_by_issue_by_arm"][:,col],z["err_sum_by_issue_by_arm"][:,col]
    path = LONG_BASE / f"L{lead}_sufficient.npz"
    with np.load(path,allow_pickle=False) as z:
        return path,z["issue_idx"],z["n_by_issue"],z["error_by_issue"][:,list(z["methods"]).index("slow11")]


def classical():
    source = {}
    for leads, group in ((SHORT,"short"),(LONG,"long")):
        rows=[]
        for lead in leads:
            path,t,n,error = proposed(lead)
            suffix = "_long" if group=="long" else ""
            baseline = EARLIER / f"T1b_ar24_L{lead}_lag00_intercept{suffix}.npz"
            with np.load(baseline,allow_pickle=False) as z:
                np.testing.assert_array_equal(t,z["issue_idx"])
                np.testing.assert_array_equal(n,z["n_by_issue"])
                np.testing.assert_array_equal(t,np.arange(START,END-lead))
                for reference, key in (("AR(24), lags 0–23","ar24_error_total"),
                                       ("persistence","persistence_t_error_total")):
                    add(rows,f"SCS_R2_{group}_classical_14",lead,"all",reference,t,n,error,z[key])
            source[str(lead)]={str(f):source_digest(f) for f in (path,baseline)}
        assert len(rows)==14
        stats(OUT/f"scs_classical_baselines_{group}_14_paired_comparisons.csv",rows)
    write_json(OUT/'scs_classical_baselines_input_hashes.json',source)


def wind():
    base_dir=R4/"out/T_wind"
    rows=[]
    key_reference=None
    for lead,directory in ((6,WIND6),(24,base_dir),(72,base_dir)):
        config=source_digest(directory/"config.json")
        for sigma in (1,2,3):
            noisy=[]
            base_reference=None
            for seed in (101,202,303):
                path=directory/f"L{lead}_sigma{sigma}_seed{seed}.npz"
                with np.load(path,allow_pickle=False) as z:
                    assert str(z["config_sha256"])==config and int(z["seed"])==seed
                    assert abs(float(z["measured_vector_rmse"])-sigma)<1e-5
                    index=[z[key] for key in ("issue_idx","grid_id","valid")]
                    if key_reference is None:
                        key_reference=index
                    else:
                        for a,b in zip(key_reference,index):
                            np.testing.assert_array_equal(a,b)
                    t,g,valid=index
                    np.testing.assert_array_equal(z["target_idx"],t+lead)
                    a=circular_error(z["prediction_deg"].astype(float),z["truth_deg"])
                    b=circular_error(z["base_prediction_deg"].astype(float),z["truth_deg"])
                    np.testing.assert_allclose(a-b,z["difference_deg"],atol=5e-5,rtol=0.)
                    if base_reference is None:
                        base_reference=b[valid]
                    else:
                        np.testing.assert_array_equal(base_reference,b[valid])
                    noisy.append(a[valid])
            a=np.mean(noisy,axis=0)
            add(rows,"SCS_R2_history_wind_9",lead,"all",f"sigma_{sigma}",
                t[valid],np.ones(valid.sum()),a,base_reference,end=END-73)
    assert len(rows)==9
    result = stats(OUT/'scs_6_24_72h_historical_wind_nine_comparisons.csv',rows)
    print("Wind cases:", [(r["lead_h"],r["reference"],round(r["difference_deg"],4))
                         for r in result if r["block_days"]==7],flush=True)


def accepted_local():
    records=[(p,read_json(p)) for p in LOCAL.glob("*.json") if "__probe" not in p.stem
             and p.name!="follow_failures.json"]
    return [(path,record) for path,record in records if record.get("complete")]


def new_long():
    pairs={}
    sources={"task":{},"controller":{}}
    certified=accepted_local()
    assert len(certified)==60 and len(list(PAIR.glob("pair_acceptance*.json")))==30
    from evaluate_controller_r3 import assignment
    local_keys={(r["arch"],r["group"],r["seed"],r["target"]) for _,r in certified}
    assert local_keys==set(assignment())
    points={}
    for path,rec in certified:
        npz=path.with_suffix(".npz")
        assert source_digest(npz)==rec["npz_sha256"]
        with np.load(npz,allow_pickle=False) as z:
            assert str(z["weight"])==rec["binding"]["best"]
            assert int(z["next_hour"])==len(z["issue_idx"])
            leads,t=z["leads"],z["issue_idx"]
            np.testing.assert_array_equal(t,np.arange(START,END-min(leads)))
            for col,lead in enumerate(leads):
                length=END-lead-START
                key=(rec["arch"],int(lead),rec["seed"],rec["target"])
                e,n=z["err_sum"][:length,col],z["cnt"][:length,col]
                assert np.isfinite(e).all() and (e>=0).all() and (n>0).all()
                np.testing.assert_allclose(e.sum()/n.sum(),rec["mae_by_lead"][col],atol=1e-10)
                assert key not in pairs
                pairs[key]=t[:length],n,e
        sources["controller"][path.stem]=rec["npz_sha256"]
    provenance=read_json(TASK/"provenance.json")
    for path in sorted(TASK.glob("*.npz")):
        arch, group, seed, version, target=path.stem.split("__")
        leads=LONG[:-1] if group=="long" else LONG[-1:]
        with np.load(path,allow_pickle=False) as z:
            for lead in leads:
                key=(arch,lead,int(seed[1:]),target)
                assert key not in pairs
                pairs[key]=tuple(z[f"L{lead}_{name}"] for name in ("issue_idx","n_by_issue","error_total"))
        assert path.stem in provenance
        sources["task"][path.stem]=source_digest(path)
    arches=sorted({k[0] for k in pairs})
    targets=("direct","residual_m0")
    expected={(arch,lead,seed,target) for arch in arches for lead in LONG
              for seed in (42,43,44) for target in targets}
    assert len(arches)==10 and set(pairs)==expected
    families={name:[] for name in
              ("proposed_vs_residual_70","proposed_vs_direct_70","residual_vs_direct_70","residual_vs_m0_70")}
    diagnostics=[]
    for lead in LONG:
        path=LONG_BASE/f"L{lead}_sufficient.npz"
        with np.load(path,allow_pickle=False) as z:
            t,n=z["issue_idx"],z["n_by_issue"]
            m={k:z["error_by_issue"][:,i] for i,k in enumerate(z["methods"])}
        for arch in arches:
            sums={}
            seeds_mae={}
            for target in targets:
                errors=[]
                for seed in (42,43,44):
                    tt,nn,err=pairs[arch,lead,seed,target]
                    np.testing.assert_array_equal(t,tt)
                    np.testing.assert_array_equal(n,nn)
                    errors.append(err)
                sums[target]=np.mean(errors,axis=0)
                seeds_mae[target]=[float(e.sum()/n.sum()) for e in errors]
            direct,residual=sums["direct"],sums["residual_m0"]
            points[(arch,lead)] = dict(architecture=arch,lead=lead,n=int(n.sum()),
                proposed=float(m["slow11"].sum()/n.sum()),m0=float(m["m0"].sum()/n.sum()),
                season3=float(m["season3"].sum()/n.sum()),
                direct=float(np.mean(seeds_mae["direct"])),direct_sd=float(np.std(seeds_mae["direct"],ddof=1)),
                residual=float(np.mean(seeds_mae["residual_m0"])),residual_sd=float(np.std(seeds_mae["residual_m0"],ddof=1)))
            cases = {
                "proposed_vs_residual_70": (m["slow11"],residual,"residual_m0"),
                "proposed_vs_direct_70": (m["slow11"],direct,"direct"),
                "residual_vs_direct_70":(residual,direct,"direct"),
                "residual_vs_m0_70": (residual,m["m0"],"m0"),
            }
            for tag,(a,b,reference) in cases.items():
                add(families[tag],"SCS_R2_"+tag,lead,arch,reference,t,n,a,b)
                diagnostics.append(dict(family=tag,architecture=arch,lead=lead,
                    **daily_dependence(t-START,a-b,n,int((t[-1]-START)//24+1))))
    write_csv(OUT/'scs_ten_architectures_long_lead_main_table.csv',list(points.values()))
    all_stats=[]
    for tag,cases in families.items():
        assert len(cases)==70
        for days in DAYS:
            all_stats.extend(bootstrap_family(cases,days,B,SEED))
    write_csv(OUT/'scs_ten_architectures_four_long_lead_families.csv',all_stats)
    write_csv(OUT/'scs_long_lead_error_difference_dependence.csv',diagnostics)
    write_json(OUT/'combined_numerical_acceptance.json',dict(training_accepted=120,
               fullwindow_accepted=120,controller_pairs=30,task_evaluations=60,
               timescales_hours=LONG, bootstrap=B,block_days=DAYS,seeds=[42,43,44],
               family_size={f:70 for f in families}, sources=sources,
               effect="Mean paired circular error totals over fixed seeds",
               intervals="Pairwise percentile intervals, multiplicity assessed separately by Holm"))
    print("All 120 new full-window evaluations and four long-lead statistics families verified.",flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--available-only",action="store_true")
    cli.add_argument("--wait",action="store_true")
    args=cli.parse_args()
    if not args.wait:
        classical()
        wind()
    if args.available_only:
        return
    if args.wait:
        while len(accepted_local())<60 or len(list(PAIR.glob("pair_acceptance*.json")))<30:
            if (LOCAL/"follow_failures.json").exists():
                raise RuntimeError("Full-window evaluator recorded an error; see its failure ledger")
            print(f"Waiting for controller full-window results: {len(accepted_local())}/60",flush=True)
            time.sleep(30)
        assert (OUT/'scs_6_24_72h_historical_wind_nine_comparisons.csv').is_file()
        assert (OUT/'scs_classical_baselines_long_14_paired_comparisons.csv').is_file()
    new_long()


if __name__=="__main__":
    main()
