"""Evaluate the accepted 14-lead West Coast model from the rebuilt ERA5 axis."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
FIXTURE=ROOT/"examples/us_west_14lead"
sys.path.insert(0,str(FIXTURE))
from portable_newregion14_inference import LEADS, PortableRegionalPredictor

ORIGIN=np.datetime64("2019-01-01T00","h")
BEGIN=np.datetime64("2025-01-01T00","h")
END=np.datetime64("2026-07-01T00","h")


def err(a,b):
    return np.abs((a.astype(float)-b+180)%360-180)


def row(t):
    return int((t-ORIGIN)/np.timedelta64(1,"h"))


def inputs(axis):
    fields=np.load(axis/"feat.npy",mmap_mode="r",allow_pickle=False)
    assert fields.shape==(65712,423,8)
    with np.load(FIXTURE/"grid.npz",allow_pickle=False) as expected,np.load(axis/"grid.npz",allow_pickle=False) as incoming:
        for key in ("row","col","point_latitude","point_longitude"):
            np.testing.assert_array_equal(expected[key],incoming[key])
    return fields


def check_in_situ(fields,model):
    with np.load(ROOT/"evidence/west_coast/buoy14_paired_predictions.npz",allow_pickle=False) as reference:
        samples=[(int(j),i) for j in range(0,4344,2100) for i in range(len(LEADS))]
        largest=0.
        for j,i in samples:
            h=LEADS[i]; target=reference["target_time"][j].astype("datetime64[h]")
            t=row(target)-h
            times=ORIGIN+np.arange(t-168,t+1).astype("timedelta64[h]")
            p,_,ready=model.predict(fields[t-168:t+1],times)
            point=reference["point_id"]; keep=reference["common_mask"][j]
            np.testing.assert_array_equal(ready[point[keep]],True)
            distance=err(p[point[keep],i],reference["prediction"][j,keep,i])
            if distance.size:
                largest=max(largest,float(distance.max()))
        assert largest < 1e-4, largest
    return {"station_time_lead_configurations":len(samples),"max_error_deg":largest}


def evaluate(fields,model,out,begin=BEGIN,end=END):
    t=np.arange(row(begin),row(end),dtype=np.int64)
    largest=row(END)
    counts=np.zeros((len(t),len(LEADS)),np.int32)
    errors=np.zeros(counts.shape)
    references=np.zeros(counts.shape)
    for j,x in enumerate(t):
        stamp=ORIGIN+np.arange(x-168,x+1).astype("timedelta64[h]")
        a,b,valid=model.predict(fields[x-168:x+1],stamp)
        for col,L in enumerate(LEADS):
            target=x+L
            if target>=largest:
                continue
            sc=fields[target,:,:2]
            y=(np.rad2deg(np.arctan2(sc[:,0],sc[:,1]))%360).astype(float)
            finite=valid & np.isfinite(y) & np.isfinite(a[:,col]) & np.isfinite(b[:,col])
            counts[j,col]=finite.sum()
            errors[j,col]=err(a[finite,col],y[finite]).sum()
            references[j,col]=err(b[finite,col],y[finite]).sum()
        if (j+1)%100==0:
            print(f"Completed {j+1}/{len(t)} issues",flush=True)
    np.savez_compressed(out/"west_era5_recomputed.npz",issue_idx=t,leads=LEADS,counts=counts,
                        error_sums=errors,M0_sums=references)
    n=counts.sum(axis=0)
    rows=[dict(lead_h=L,n=int(k),proposed_deg=float(a/k),M0_deg=float(b/k))
          for L,k,a,b in zip(LEADS,n,errors.sum(axis=0),references.sum(axis=0),strict=True) if k]
    with (out/"scores.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if (begin,end)==(BEGIN,END):
        with np.load(ROOT/"data/statistical_inputs/west_era5_sufficient.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(t,z["issue_idx"])
            np.testing.assert_array_equal(counts,z["counts"])
            # Directional floating point decoding can vary in the last digits.
            np.testing.assert_allclose(errors.sum(axis=0)/n,z["error_sums"].sum(axis=0)/n,rtol=0,atol=1e-4)
            np.testing.assert_allclose(references.sum(axis=0)/n,z["M0_sums"].sum(axis=0)/n,rtol=0,atol=1e-4)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--axis",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--probe",action="store_true",help="Check frozen station predictions and evaluate 24 test issues")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    fields=inputs(a.axis)
    model=PortableRegionalPredictor(FIXTURE)
    verify=check_in_situ(fields,model)
    scores=evaluate(fields,model,a.out,BEGIN,BEGIN+np.timedelta64(24,"h") if a.probe else END)
    report={"probe":a.probe,"in_situ_prediction_check":verify,"scores":scores,"seconds":round(perf_counter()-start,3)}
    (a.out/"recompute_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
