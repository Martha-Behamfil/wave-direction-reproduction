"""Check the fitted South China Sea short-lead forecasts at three full-grid test issues."""
import argparse
import csv
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model_assets/scs_feature_source/src"))
from predictor import Predictor

LEADS = (1, 3, 6, 12, 24, 48, 72)
ISSUES = (210384, 216240, 223200)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", type=Path, required=True, help="Directory containing the rebuilt South China Sea arrays")
    args = parser.parse_args()
    feat = np.load(args.axis / "feat.npy", mmap_mode="r")
    times = np.load(args.axis / "times.npy", allow_pickle=False)
    days = times.astype("datetime64[D]")
    doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
    hour = (times.astype("datetime64[h]") - days).astype(int)
    model = Predictor()
    overlay = np.load(ROOT / "model_assets/scs_preprocessing/h10_m0_cols279_302_by_hour.npy", mmap_mode="r")
    six = ROOT / "model_assets/scs_six_hour/full"
    trees = [lgb.Booster(model_str=(six.parent/f"gbm_{component}.txt").read_text(encoding="utf-8")) for component in ("sin","cos")]
    beta = json.loads((six/"selection_before_test.json").read_text(encoding="utf-8"))["beta"]
    coords = np.column_stack(((model.lat[model.jj]-10)/10,(model.lon[model.ii]-100)/20)).astype("float32")
    weights, keys = {}, {}
    for lead in LEADS:
        folder = ROOT / ("configs/scs_six_hour/6h_weights" if lead==6 else "model_assets/scs_short")
        filename = f"W_L{lead}_h9f_A_lam0.2.npz" if lead < 6 else f"R3_W_L{lead}_h10m0full.npz"
        with np.load(folder/filename, allow_pickle=False) as saved:
            weights[lead] = saved["W"]
        with (ROOT/f"evidence/scs_classical/per_issue/lead_{lead:04}h.csv").open(encoding="utf-8-sig") as stream:
            keys[lead] = {row["issue_utc"]:row for row in csv.DictReader(stream)}
    rows = []
    for issue in ISSUES:
        prior = slice(issue-168, issue+1)
        hist = feat[prior]
        truth = {name:(np.degrees(np.arctan2(np.nan_to_num(hist[:,:,2*i]),np.nan_to_num(hist[:,:,2*i+1])))%360).astype("float32")
                 for i,name in enumerate(("mwd","mdww","mdts"))}
        window = dict(doy=doy[prior].astype(float),hour=hour[prior].astype(float),u=hist[:,:,6],v=hist[:,:,7],true=truth)
        features = model.build_feats(window, 0, "h10")[-1].copy()
        features[:,279:303] = overlay[issue]
        time_key = str(times[issue].astype("datetime64[h]"))
        for lead in LEADS:
            w = weights[lead]
            x = features[:,:w.shape[1]]
            sc = np.einsum("nf,nfc->nc", x, w)
            prediction = np.degrees(np.arctan2(sc[:,0],sc[:,1]))%360
            if lead == 6:
                lin = prediction.astype("float32")
                rad = np.deg2rad(lin)
                tree_input = np.column_stack((x, np.sin(rad), np.cos(rad), coords))
                s,c = [tree.predict(tree_input,num_threads=4) for tree in trees]
                prediction = (lin + beta * np.degrees(np.arctan2(s,c)))%360
            target = feat[issue+lead,:,:2].astype(float)
            valid = np.isfinite(target).all(axis=1) & np.any(target!=0,axis=1)
            angle = np.degrees(np.arctan2(target[:,0],target[:,1]))
            mae = float(np.abs((prediction[valid]-angle[valid]+180)%360-180).mean())
            reference = keys[lead][time_key]
            n = int(reference["n_valid"])
            expected = float(reference["proposed_error_sum_deg"])/n
            assert valid.sum()==n,(lead,time_key,n)
            rows.append(dict(lead_h=lead,issue=time_key,n=n,mae=mae,reference_mae=expected,abs_delta=abs(mae-expected)))
    print(json.dumps(rows,indent=2))
    if max(r["abs_delta"] for r in rows)>0.002:
        raise ValueError("At least one issue-mean circular MAE differs by more than 0.002 degree")

if __name__=="__main__":
    main()
