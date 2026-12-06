"""Matched h10 vs h10+5 target wind, preserving E23 issue blocks and training stride."""
import argparse
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "reviewer_core_staged"))
from historical_features import make_h9_h10_builder
from paired_block_statistics import paired_block_stats

ORIGIN = np.datetime64("2001-01-01T00", "h")
LEADS = (24, 72)
STRIDE = {24: 1, 72: 12}
DIM = 347
LAMBDAS = (1.0, 5.0, 25.0, 50.0, 100.0, 200.0)
SEEDS = (101, 202, 303)
CALM = 0.5


def axis_index(timestamp):
    return int((np.datetime64(timestamp, "h") - ORIGIN) / np.timedelta64(1, "h"))


def half_years(years):
    for year in years:
        yield axis_index(f"{year}-01-01"), axis_index(f"{year}-07-01")
        yield axis_index(f"{year}-07-01"), axis_index(f"{year+1}-01-01")


def angle(x):
    return np.degrees(np.arctan2(x[..., 0], x[..., 1])) % 360


def circular_error(p, t):
    return np.abs((np.asarray(p, dtype=float) - t + 180) % 360 - 180)


def wind_features(uv):
    u, v = uv[..., 0], uv[..., 1]
    speed = np.hypot(u, v)
    s = np.divide(-u, speed, out=np.zeros_like(speed), where=speed > CALM)
    c = np.divide(-v, speed, out=np.zeros_like(speed), where=speed > CALM)
    return np.stack((u, v, speed, s, c), axis=-1)


def rec_for(axis, lo, hi):
    hours = ORIGIN + np.arange(lo, hi) * np.timedelta64(1, "h")
    day = hours.astype("datetime64[D]")
    doy = ((day - hours.astype("datetime64[Y]").astype("datetime64[D]")) / np.timedelta64(1, "D")).astype(float) + 1
    hod = ((hours - day) / np.timedelta64(1, "h")).astype(float)
    a = axis[lo:hi]
    directions = {name: angle(a[:, :, col:col+2]).astype(np.float32)
                  for name, col in (("mwd", 0), ("mdww", 2), ("mdts", 4))}
    return dict(doy=doy, hour=hod, u=a[:, :, 6], v=a[:, :, 7], true=directions)


def issue_chunks(intervals, stride, batch, limited):
    for start, end in intervals:
        issues = np.arange(start + 72, end - 720, stride)
        if limited:
            issues = issues[:min(len(issues), 32)]
        for k in range(0, len(issues), batch):
            yield start, issues[k:k+batch]


def per_grid_features(axis, builder, start, issues, points):
    lo = max(start, int(issues[0]) - 168)
    hi = int(issues[-1]) + 1
    h = builder(rec_for(axis, lo, hi), 0)
    return h[issues-lo][:, points].astype(np.float64)


def wind_noise(uv_shape, t, g, latitude, longitude, seed):
    lat = (latitude - latitude.mean()) / latitude.std()
    lon = (longitude - longitude.mean()) / longitude.std()
    b = np.stack((np.ones(len(lat)), lon, lat, lon * lat))
    b /= np.sqrt((b*b).mean(axis=1, keepdims=True))
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(int(t.max()-t.min()+1), 2, 4))
    rho = np.exp(-1/6)
    for k in range(1, len(c)):
        c[k] = rho*c[k-1] + np.sqrt(1-rho**2)*c[k]
    v = np.einsum("ncm,mn->nc", c[t-t.min()], b[:, g])
    assert v.shape == uv_shape
    return v


def model_fit(axis, builder, points, lead, smoke):
    train_periods = list(half_years(range(2001, 2024)))
    val_periods = list(half_years([2024]))
    if smoke:
        train_periods = train_periods[:2]
        val_periods = val_periods[:1]
    limits = (axis_index("2024-01-01"), axis_index("2025-01-01"))
    stride = STRIDE[lead]
    wind_sum, wind_sq = np.zeros(5), np.zeros(5)
    n = 0
    for start, t in issue_chunks(train_periods, stride, 384, smoke):
        assert int(t[-1]) + lead < limits[0]
        z = wind_features(axis[t[:,None]+lead, points, 6:8].astype(float))
        wind_sum += z.sum((0,1))
        wind_sq += (z*z).sum((0,1))
        n += z.shape[0]*z.shape[1]
    mu = wind_sum/n
    sd = np.maximum(np.sqrt(np.maximum(0, wind_sq/n-mu**2)), 1e-8)
    gram = np.zeros((len(points), DIM+5, DIM+5))
    rhs = np.zeros((len(points), DIM+5, 2))
    block_count = 0
    batch = max(1, 384//stride)
    for start, t in issue_chunks(train_periods, stride, batch, smoke):
        h = per_grid_features(axis, builder, start, t, points)
        tw = wind_features(axis[t[:,None]+lead, points, 6:8].astype(float))
        x = np.ascontiguousarray(np.concatenate((h,(tw-mu)/sd), axis=-1).transpose(1,0,2))
        y = np.ascontiguousarray(axis[t[:,None]+lead, points, :2].astype(float).transpose(1,0,2))
        assert np.isfinite(x).all() and np.isfinite(y).all()
        gram += x.transpose(0,2,1) @ x
        rhs += x.transpose(0,2,1) @ y
        block_count += 1
        if block_count % 25 == 0:
            print(f"{lead} h accumulated {block_count} train blocks", flush=True)
    sizes = (DIM,DIM+5)
    candidates = [[np.linalg.solve(gram[:, :d,:d]+lam*np.eye(d)[None],rhs[:,:d])
                   for lam in LAMBDAS] for d in sizes]
    packed = [np.concatenate(c, axis=2) for c in candidates]
    errors = np.zeros((2,len(LAMBDAS)))
    nval = 0
    for start,t in issue_chunks(val_periods,1,384,smoke):
        assert int(t[0])+lead >= limits[0] and int(t[-1])+lead < limits[1]
        h = per_grid_features(axis,builder,start,t,points)
        z = wind_features(axis[t[:,None]+lead,points,6:8].astype(float))
        full = np.concatenate((h,(z-mu)/sd),axis=-1)
        truth = angle(axis[t[:,None]+lead,points,:2].astype(float)).T
        for j,d in enumerate(sizes):
            pred = angle((np.ascontiguousarray(full[:,:,:d].transpose(1,0,2))@packed[j])
                         .reshape(len(points),len(t),len(LAMBDAS),2))
            errors[j] += circular_error(pred,truth[:,:,None]).sum((0,1))
        nval += len(t)*len(points)
    ix = errors.argmin(axis=1)
    return (candidates[0][ix[0]], candidates[1][ix[1]], mu, sd,
            dict(n_train=n,n_val=nval,lambda_history=LAMBDAS[ix[0]],lambda_augmented=LAMBDAS[ix[1]],
                 validation_mae_by_arm=(errors/nval).tolist()))


def score(axis, meta, material, lead, model, output):
    wh, wa, mu, sd, config = model
    t, g = material["issue_idx"], material["grid_id"]
    keep = material[f"L{lead}_valid"]
    t, g = t[keep], g[keep]
    h = material["h10"][keep].astype(float)
    truth = material[f"L{lead}_truth_deg"][keep]
    uv = axis[t+lead,g,6:8].astype(float)
    assert np.isfinite(uv).all()
    assert np.max(circular_error(truth,angle(axis[t+lead,g,:2].astype(float)))) < 1e-4
    def hist():
        return angle(np.einsum("nd,ndk->nk",h,wh[g],optimize=True))
    history_sc = np.einsum("nd,ndk->nk",h,wa[g,:DIM],optimize=True)
    def augmented(wind):
        tw = (wind_features(wind)-mu)/sd
        return angle(history_sc+np.einsum("nd,ndk->nk",tw,wa[g,DIM:],optimize=True))
    p0,p1 = hist(), augmented(uv)
    assert np.array_equal(p1,augmented(uv+np.zeros_like(uv)))
    b0,b1 = circular_error(p0,truth),circular_error(p1,truth)
    pack = dict(issue_idx=t,grid_id=g,target_idx=t+lead,truth_deg=truth,
                clean_history_prediction_deg=p0,clean_augmented_prediction_deg=p1)
    jj,ii = np.where(meta["ocean"])
    report = dict(lead=lead,history_mae=float(b0.mean()),augmented_mae=float(b1.mean()),
                  clean_augmented_minus_history=paired_block_stats(b1-b0,t), fit=config,
                  perturbation={},zero_gate_max_deg=0.)
    fields = {s:wind_noise(uv.shape,t+lead,g,meta["lat"][jj],meta["lon"][ii],s) for s in SEEDS}
    for sigma in (1,2,3):
        ds,actual = [],[]
        for seed in SEEDS:
            noise=fields[seed]*sigma/np.sqrt((fields[seed]**2).sum(1).mean())
            measured=float(np.sqrt((noise**2).sum(1).mean()))
            pred=augmented(uv+noise)
            ds.append(circular_error(pred,truth)-b1)
            actual.append(measured)
            pack[f"sigma{sigma}_seed{seed}_prediction_deg"]=pred
        report["perturbation"][str(sigma)] = dict(actual_rmse=actual,per_seed_delta=[float(d.mean()) for d in ds],
                delta=paired_block_stats(np.mean(ds,axis=0),t))
    np.savez_compressed(output/f"L{lead}_matched_predictions.npz",**pack)
    (output/f"L{lead}_matched_result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--axis", required=True, type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--leads",nargs="+",type=int,choices=LEADS,default=LEADS)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    work = ROOT
    axis=np.load(a.axis,mmap_mode="r",allow_pickle=False)
    meta=np.load(work/"model_assets/scs_m5/v7_weights_main.npz",allow_pickle=False)
    models=work/"model_assets/scs_feature_source/models"
    material=np.load(work/"evidence/target_wind/material24_72.npz",allow_pickle=False)
    builder=make_h9_h10_builder(meta,np.load(models/"m0_table.npz",allow_pickle=False),
                                np.load(models/"eof_basis_h10.npz",allow_pickle=False))
    assert axis.shape==(223376,563,8) and axis_index("2025-01-01")==210384
    points=np.array([0,281,562]) if a.smoke else np.arange(563)
    for lead in a.leads:
        model=model_fit(axis,builder,points,lead,a.smoke)
        if a.smoke:
            print(f"SMOKE only, {lead} h: {model[-1]}",flush=True)
        else:
            score(axis,meta,material,lead,model,a.output)


if __name__=="__main__":
    main()

