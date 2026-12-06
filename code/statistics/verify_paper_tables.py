"""Cross-check the numerical cells in the second-revision manuscript."""

import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "target_wind"))
from paired_block_statistics import paired_block_stats
SHORT=(1,3,6,12,24,48,72)
LONG=(120,168,240,360,540,720,4320)
NUMBER=re.compile(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?",re.I)


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def journal_table(tag):
    with (ROOT/"reference_tables"/f"Table_{tag}.csv").open(encoding="utf-8",newline="") as f:
        return list(csv.reader(f))


def read_lookup(path):
    return {(int(r["lead_h"]),r["group"],r["reference"],int(r["block_days"])):r for r in records(path)}


def csvout(out,name,items):
    with (out/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def model(name):
    return {"itransformer":"itrans","convlstm_spatial":"convlstm"}.get(name.lower(),name.lower())


def norm(text):
    return text.replace("−","-")


def lead_hour(label):
    return 4320 if "180 d" in label else int(label.split()[0])


def circ(pred,obs):
    return np.abs((pred-obs+180)%360-180)


def direction_distance(a,b):
    a,b = (np.deg2rad(np.asarray(x,dtype=float)) for x in (a,b))
    d=np.sin((b[0]-a[0])/2)**2 + np.cos(a[0])*np.cos(b[0])*np.sin((b[1]-a[1])/2)**2
    return 6371.0*2*np.arcsin(np.sqrt(d))


def verify(stats,out,field_results):
    out.mkdir(parents=True,exist_ok=True)
    table_counts={}

    def val(tag,cell,number):
        text=norm(cell).strip().replace(",","")
        assert NUMBER.fullmatch(text), (tag,cell)
        if "e" in text.lower():
            scale=float(text)
            exponent=int(text.lower().split("e")[1])
            digits=len(text.lower().split("e")[0].split(".")[-1]) if "." in text.lower().split("e")[0] else 0
            half=.5*10**(exponent-digits)
        else:
            scale=float(text)
            half=.5*10**(-len(text.split(".")[1])) if "." in text else .5
        assert abs(scale-float(number))<=half+1e-9, (tag,cell,number)
        table_counts[tag]=table_counts.get(tag,0)+1

    def stats_cols(tag,cell,r,point=True):
        nums=NUMBER.findall(norm(cell))
        targets=[r["difference_deg"], r["ci95_low"], r["ci95_high"]] if point else [r["ci95_low"],r["ci95_high"]]
        assert len(nums)==len(targets),(tag,cell)
        for c,x in zip(nums,targets,strict=True):
            val(tag,c,x)

    def adj(tag,cell,rows):
        for c,r in zip(cell.split("/"),rows,strict=True):
            val(tag,c,r["holm_p"])

    def sig(tag,cell,chosen,leading):
        n=sum(all(float(r["holm_p"])<.05 for r in cases)
              and (not leading or float(cases[0]["difference_deg"])<0)
              for cases in chosen.values())
        assert cell==f"{n}/10",(tag,cell,n)
        table_counts[tag]=table_counts.get(tag,0)+1

    def names_for(axis,registry):
        return {r.get("reference") if axis=="reference" else r["group"] for r in registry.values()}

    def comparisons(table, leads, dl_rows, arch_names, comparable,
                    clim_rows=None, short_rows=None, direction=True):
        for row in journal_table(table)[1:]:
            name=row[0]
            for lead,cell in zip(leads,row[1:],strict=True):
                if name=='Significant at all three block lengths':
                    runs={m:[dl_rows[(lead,m if comparable=="group" else "ALL",m if comparable=="reference" else ("direct" if table=="7(d)" else "residual_m0"),b)]
                             for b in (7,14,28)] for m in arch_names}
                    sig(table,cell,runs,direction)
                elif name=='Proposed method':
                    m=next(iter(arch_names))
                    r=dl_rows[(lead,m if comparable=="group" else "ALL",m if comparable=="reference" else ("direct" if table=="7(d)" else "residual_m0"),7)]
                    val(table,cell,r["proposed_mae_deg"])
                elif name in ('Persistence',"AR(24)"):
                    ref=("persistence" if name=='Persistence' else "AR(24), lags 0–23")
                    val(table,cell,classical[(lead,"all",ref,7)]["reference_mae_deg"])
                elif name in ("M0",'Climatology M0','Seasonal correction only'):
                    ref="season3" if name=='Seasonal correction only' else "m0"
                    if clim_rows:
                        v=clim_rows[(lead,"ALL",ref,7)]["reference_mae_deg"]
                    else:
                        v=short_rows[str(lead)]["full_train_m0_mae"]
                    val(table,cell,v)
                else:
                    label=next(m for m in arch_names if model(m)==model(name))
                    r=dl_rows[(lead,label if comparable=="group" else "ALL",label if comparable=="reference" else ("direct" if table=="7(d)" else "residual_m0"),7)]
                    val(table,cell,r["reference_mae_deg"])

    classical=read_lookup(stats/"classical_short.csv")|read_lookup(stats/"classical_long.csv")
    source=read_lookup(stats/"short_declared_separate_holm.csv")
    short={k:r for k,r in source.items() if r["family"]=="SCS_R2_short_fixed_70"}
    short_point=json.loads((ROOT/"data/statistical_inputs/reference/short_reference_points.json").read_text(encoding="utf-8"))["leads"]
    clim=read_lookup(stats/"long_climatology.csv")
    comparisons("7(a)",SHORT,short,names_for("reference",short),"reference",short_rows=short_point)
    for tag,group in (("7(b)","residual"),("7(d)","direct")):
        rows=read_lookup(stats/f"long_proposed_vs_{group}_70.csv")
        comparisons(tag,LONG,rows,names_for("group",rows),"group",clim_rows=clim)

    for row in journal_table("7(c)")[1:]:
        lead=lead_hour(row[0])
        for cell,adjcells,ref in zip(row[1:3],row[3].split(";"),("persistence","AR(24), lags 0–23"),strict=True):
            stats_cols("7(c)",cell,classical[(lead,"all",ref,7)])
            adj("7(c)",adjcells,[classical[(lead,"all",ref,i)] for i in (7,14,28)])

    residual=read_lookup(stats/"short_proposed_vs_residual.csv")
    for label,arch,mae,interval in journal_table("7(e)")[1:]:
        r=residual[(lead_hour(label),"itrans" if arch=="iTransformer" else arch.lower(),"residual",7)]
        val("7(e)",mae,r["reference_mae_deg"])
        stats_cols("7(e)",interval,r)

    diag=[]
    for lead in (6,12,24,48,72):
        with np.load(ROOT/"data/statistical_inputs/current_linear_ablation"/f"L{lead}.npz",allow_pickle=False) as z:
            arms=z["arms"]
            mea=z["err_sum_by_issue_by_arm"].sum(axis=0)/z["n_by_issue_by_arm"].sum(axis=0)
            diag.append({"lead_h":lead,**dict(zip(arms,mea,strict=True)),"M0":z["m0full_err_sum_by_issue"].sum()/z["m0full_n_by_issue"].sum()})
    diagnostic={r["lead_h"]:r for r in diag}
    csvout(out,"Table_8a_linear_feature_mae.csv",diag)
    for row in journal_table("8(a)")[1:]:
        h=int(row[0])
        ref=source[(h,"ALL","M0",7)]
        values=diagnostic.get(h)
        val("8(a)",row[1],ref["proposed_mae_deg"])
        val("8(a)",row[2],ref["reference_mae_deg"])
        if values:
            for cell,key in zip(row[3:8],("wind_only","wave_only","noEOF","noNeighbourhood","noM0relative"),strict=True):
                val("8(a)",cell,values[key])
        stats_cols("8(a)",row[8],ref)

    for label,n,m0,mp,season,sp in journal_table("8(b)")[1:]:
        h=lead_hour(label)
        for value,p,ref in ((m0,mp,"m0"),(season,sp,"season3")):
            s=clim[(h,"ALL",ref,7)]
            val("8(b)",n,s["n"])
            stats_cols("8(b)",value,s)
            adj("8(b)",p,[clim[(h,"ALL",ref,b)] for b in (7,14,28)])
    six=read_lookup(stats/"six_hour_components.csv")
    for row,ref in zip(journal_table("8(c)")[1:],("full_linear","wave_only","noM0relative","noNeighbourhood"),strict=True):
        s=six[(6,"all",ref,7)]
        for i,field in ((1,"proposed_mae_deg"),(2,"reference_mae_deg")):
            val("8(c)",row[i],s[field])
        stats_cols("8(c)",row[3],s)
        adj("8(c)",row[4],[six[(6,"all",ref,b)] for b in (7,14,28)])

    winds=read_lookup(stats/"historical_wind.csv")
    for row in journal_table("9(a)")[1:4]:
        h=lead_hour(row[0])
        for sigma,cell in enumerate(row[1:],1):
            stats_cols("9(a)",cell,winds[(h,"all",f"sigma_{sigma}",7)])
    for sigma,cell in enumerate(journal_table("9(a)")[-1][1:],1):
        values=[]
        for seed in (101,202,303):
            with np.load(ROOT/"evidence/m5_wind"/f"sigma{sigma}_seed{seed}.npz",allow_pickle=False) as z:
                values.append(float(z["sum_mwd"].sum()/z["count_mwd"].sum()))
        val("9(a)",cell,np.mean(values))

    target=[]
    for label,mae,aug,interval,noisy in journal_table("9(b)")[1:]:
        h=lead_hour(label)
        folder=ROOT/"evidence/target_wind"
        j=json.loads((folder/f"L{h}_matched_result.json").read_text(encoding="utf-8"))
        with np.load(folder/f"L{h}_matched_predictions.npz",allow_pickle=False) as z:
            error=lambda field:circ(z[field],z["truth_deg"])
            history_errors=error("clean_history_prediction_deg")
            before=history_errors.mean()
            after=error("clean_augmented_prediction_deg")
            assert len(after)==11388 and np.array_equal(z["target_idx"],z["issue_idx"]+h)
            reference=j["clean_augmented_minus_history"]
            paired=paired_block_stats(after-history_errors,z["issue_idx"],
                block_hours=reference["block_hours"],anchor_idx=reference["anchor_issue_idx"],
                nboot=reference["nboot"],seed=reference["seed"])
            np.testing.assert_allclose(paired["ci95"],reference["ci95"],rtol=0,atol=1e-5)
            noise=[np.mean([error(f"sigma{s}_seed{seed}_prediction_deg").mean()-after.mean() for seed in (101,202,303)]) for s in (1,2,3)]
        val("9(b)",mae,before)
        val("9(b)",aug,after.mean())
        stats_cols("9(b)",interval,{"difference_deg":paired["mean_difference"],
                   "ci95_low":paired["ci95"][0],"ci95_high":paired["ci95"][1]})
        for a,b in zip(noisy.split("/"),noise,strict=True):
            val("9(b)",a,b)
        target.append(dict(lead_h=h,historical=before,analysis_wind=after.mean(),sigma1=noise[0],sigma2=noise[1],sigma3=noise[2]))
    csvout(out,"Table_9b_analysis_wind.csv",target)

    for tag,parts,lookup in (("10(a)",("f1","f2","f3","main"),read_lookup(stats/"m5_folds.csv")),
                             ("10(b)",("Jan–Mar","Apr–May","Jun"),read_lookup(stats/"m5_seasons.csv"))):
        for row,g in zip(journal_table(tag)[1:],parts,strict=True):
            r=lookup[(0,g,"M5",7)]
            onward=row[4:] if tag=="10(a)" else row[1:]
            for s,k in zip(onward[:3],("proposed_mae_deg","reference_mae_deg","difference_deg"),strict=True):
                val(tag,s,r[k])
            stats_cols(tag,onward[3],r,point=False)
            if tag=="10(b)":
                r14=lookup[(0,g,"M5",14)]
                stats_cols(tag,onward[4],r14,point=False)
                for k,krow in zip(onward[5].split("/"),(r,r14),strict=True):
                    val(tag,k,krow["blocks_with_pairs"])

    for row in journal_table("11(a)")[1:]:
        point,forecast,era=([float(k) for k in row[c].split(",")] for c in (1,2,4))
        val("11(a)",row[3],direction_distance(point,forecast))
        val("11(a)",row[5],direction_distance(point,era))
    ecmwf=read_lookup(stats/"west_ecmwf.csv")
    buoy=read_lookup(stats/"west_buoys.csv")
    for row in journal_table("11(b)")[1:]:
        h=int(row[0]); er=ecmwf[(h,"ALL","ECMWF",7)]; m0=ecmwf[(h,"ALL","M0",7)]
        for i,r,k in ((1,er,"n"),(2,er,"proposed_mae_deg"),(3,er,"reference_mae_deg"),(4,m0,"reference_mae_deg")):
            val("11(b)",row[i],r[k])
        for i,r in ((5,er),(7,m0)):
            stats_cols("11(b)",row[i],r)
            val("11(b)",row[i+1],r["holm_p"])
    for tag,lookup,ref in (("11(c)",buoy,"M0"),("11(d)",ecmwf,"ECMWF"),("11(e)",ecmwf,"M0")):
        head,*rows=journal_table(tag)
        for row in rows:
            h=lead_hour(row[0])
            for station,cell in zip(head[1:],row[1:],strict=True):
                s=lookup[(h,station,ref,7)]
                m=re.fullmatch(r"(.+?)\s*·\s*n=([\d,]+)(\[.+\])",cell)
                assert m is not None, (tag,cell)
                delta,count,band=m.groups()
                val(tag,delta.replace("*","").strip(),s["difference_deg"])
                val(tag,count,s["n"])
                stats_cols(tag,band,s,point=False)
                assert ("*" in delta)==(float(s["holm_p"])<.05),(tag,cell,s["holm_p"])
    for row,view in zip(journal_table("11(f)")[1:],("mean","peak"),strict=True):
        for cell,name in zip(row[1:],("M0","ERA5","1 h","6 h","24 h"),strict=True):
            val("11(f)",cell,field_results["table_11f_circular_mae_deg"][view][name])
    return table_counts
