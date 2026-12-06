"""Rebuild the West Coast hourly axis from the versioned 90-month ERA5 files."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
ORIGIN=np.datetime64("2019-01-01T00","h")
STOP=np.datetime64("2026-07-01T00","h")


def open_paired(archive, staging):
    result={}
    with ZipFile(archive) as z:
        sources=[n for n in z.namelist() if n.endswith(".nc")]
        assert len(sources)==2, archive
        for i,name in enumerate(sources):
            path=staging/f"stream_{i}.nc"
            path.write_bytes(z.read(name))
            with xr.open_dataset(path) as f:
                f=f.sortby("latitude",ascending=False).sortby("longitude")
                order="valid_time" if "valid_time" in f.coords else "time"
                fields=("u10","v10") if "u10" in f else ("mwd","mdww","mdts","swh")
                role="wind" if fields[0]=="u10" else "wave"
                assert role not in result
                result[role]=f[list(fields)].rename({order:"time"}).transpose("time","latitude","longitude").load() if order!="time" else f[list(fields)].transpose("time","latitude","longitude").load()
    return result["wind"],result["wave"]


def build(data,out,first_period=False):
    manifest=json.loads((ROOT/"configs/west_month_registry.json").read_text(encoding="utf-8"))["months"]
    names=sorted(manifest)[:1] if first_period else sorted(manifest)
    stop=np.datetime64("2019-02-01T00","h") if first_period else STOP
    clock=np.arange(ORIGIN,stop,dtype="datetime64[h]")
    out.mkdir(parents=True,exist_ok=True)
    counts,first=0, True
    with TemporaryDirectory(prefix="oe_era5_west_") as staging:
        for month in names:
            description=manifest[month]
            archive=data/Path(description["archive"]).name
            with archive.open("rb") as stream:
                digest=file_digest(stream,"sha256").hexdigest()
            assert digest==description["sha256"], archive.name
            wind,wave=open_paired(archive,Path(staging))
            if first:
                lat,lon=wave.latitude.values,wave.longitude.values
                mask=np.isfinite(wave.swh.values).any(0)
                assert mask.shape==(19,31) and mask.sum()==423
                rr,cc=np.where(mask)
                matrix=np.lib.format.open_memmap(out/"feat.partial.npy",mode="w+",dtype=np.float32,shape=(len(clock),int(mask.sum()),8))
                first=False
            assert np.array_equal(lat,wave.latitude.values) and np.array_equal(lon,wave.longitude.values)
            wt=wave.time.values.astype("datetime64[h]")
            assert len(wt)==description["hours"] and np.array_equal(wind.time.values.astype("datetime64[h]"),wt)
            assert np.array_equal(clock[counts:counts+len(wt)],wt), archive.name
            wind=wind.sel(latitude=lat,longitude=lon)
            assert np.array_equal(wind.latitude.values,lat) and np.array_equal(wind.longitude.values,lon)
            data_month=np.empty((len(wt),mask.sum(),8),dtype=np.float32)
            for v,j in (("mwd",0),("mdww",4),("mdts",6)):
                a=np.deg2rad(wave[v].values[:,mask].astype(np.float64))
                data_month[:,:,j]=np.sin(a)
                data_month[:,:,j+1]=np.cos(a)
            data_month[:,:,2]=wind.u10.values[:,mask]
            data_month[:,:,3]=wind.v10.values[:,mask]
            matrix[counts:counts+len(wt)]=data_month
            counts+=len(wt)
    assert counts==len(clock), counts
    matrix.flush()
    del matrix
    (out/"feat.partial.npy").replace(out/"feat.npy")
    dates=clock.astype("datetime64[D]")
    years=dates.astype("datetime64[Y]")
    doy=(dates-years.astype("datetime64[D]")).astype(np.int64)+1
    hour=(clock-dates.astype("datetime64[h]")).astype(np.int64)
    np.save(out/"year.npy",years.astype(np.int64)+1970)
    np.savez_compressed(out/"axis_clock.npz",doy=doy,hour=hour,origin=np.array(str(ORIGIN)))
    np.savez_compressed(out/"grid.npz",latitude=lat,longitude=lon,ocean=mask,row=rr,col=cc,
                        point_latitude=lat[rr],point_longitude=lon[cc])
    info=dict(version="newregion_raw_axis_v1",origin=str(ORIGIN),end_exclusive=str(stop),T=counts,points=int(mask.sum()),
              channels=["mwd_sin","mwd_cos","u10","v10","mdww_sin","mdww_cos","mdts_sin","mdts_cos"],
              mask_source="201901 training-month swh finite at least once",
              wind_mapping="Exact coincident wind-grid positions")
    (out/"config.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    (out/"state.json").write_text(json.dumps({"months":{ym:{"status":"committed","sha256":manifest[ym]["sha256"]} for ym in names}},indent=2)+"\n",encoding="utf-8")
    print(f"West Coast: {len(names)} months, {counts} hours, {int(mask.sum())} points",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--first-period",action="store_true")
    a=p.parse_args()
    build(a.raw,a.out,a.first_period)
