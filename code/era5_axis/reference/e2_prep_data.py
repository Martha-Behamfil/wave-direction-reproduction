# -*- coding: utf-8 -*-
'E2 prep data.'





import os, json
import numpy as np
import xarray as xr
import pandas as pd

DATA = 'local_inputs/P072/data'
WAVES = os.path.join(DATA, "WAVES")
WIND = os.path.join(DATA, "WIND")
OUT = 'local_inputs/P073/e2_data'
os.makedirs(OUT, exist_ok=True)

prb = xr.open_dataset(os.path.join(WAVES, "2001_1-6_waves.nc"))
lat_w = prb["latitude"].values; lon_w = prb["longitude"].values
ocean = np.isfinite(prb["swh"].values).any(axis=0)
prb.close()
n_ocean = int(ocean.sum())
prb_u = xr.open_dataset(os.path.join(WIND, "2001_1-6_wind.nc"))
lat_u = prb_u["latitude"].values; lon_u = prb_u["longitude"].values
prb_u.close()
lat_idx = np.array([np.argmin(np.abs(lat_u - t)) for t in lat_w])
lon_idx = np.array([np.argmin(np.abs(lon_u - t)) for t in lon_w])


rows = []
for y in range(2001, 2027):
    for h in (["1-6", "7-12"] if y < 2026 else ["1-6"]):
        fw = os.path.join(WAVES, f"{y}_{h}_waves.nc")
        if os.path.exists(fw):
            rows.append((y, h, fw, os.path.join(WIND, f"{y}_{h}_wind.nc")))
T_total = 0
for y, h, fw, fu in rows:
    ds = xr.open_dataset(fw)
    T_total += len(ds.time.values)
    ds.close()
print(f" timestep {T_total}, ocean points {n_ocean}, features 8 → {T_total*n_ocean*8*4/1e9:.2f} GB")

mm = np.lib.format.open_memmap(os.path.join(OUT, "feat.npy"), mode="w+",
                               dtype=np.float32, shape=(T_total, n_ocean, 8))
year_arr = np.zeros(T_total, dtype=np.int16)
month_arr = np.zeros(T_total, dtype=np.int8)
t0 = 0
for y, h, fw, fu in rows:
    ds = xr.open_dataset(fw); du = xr.open_dataset(fu)
    t = pd.DatetimeIndex(ds["time"].values)
    tk = "valid_time" if "valid_time" in du.dims else "time"
    tu = pd.DatetimeIndex(du[tk].values)
    _, isel, iu = np.intersect1d(t.values, tu.values, return_indices=True)
    blk = np.zeros((len(isel), n_ocean, 8), dtype=np.float32)
    for k, v in enumerate(["mwd", "mdww", "mdts"]):
        a = ds[v].values[isel][:, ocean].astype(np.float32)
        rad = np.deg2rad(a)
        blk[:, :, 2 * k] = np.sin(rad); blk[:, :, 2 * k + 1] = np.cos(rad)
    blk[:, :, 6] = du["u10"].values.astype(np.float32)[iu][:, lat_idx][:, :, lon_idx][:, ocean]
    blk[:, :, 7] = du["v10"].values.astype(np.float32)[iu][:, lat_idx][:, :, lon_idx][:, ocean]
    mm[t0:t0 + len(isel)] = blk
    year_arr[t0:t0 + len(isel)] = t[isel].year
    month_arr[t0:t0 + len(isel)] = t[isel].month
    t0 += len(isel)
    ds.close(); du.close()
    print(f"  {y}-{h} total {t0}/{T_total}", flush=True)
mm.flush()
np.save(os.path.join(OUT, "year.npy"), year_arr)
np.save(os.path.join(OUT, "month.npy"), month_arr)
json.dump({"T_total": int(T_total), "n_ocean": n_ocean, "feat": 8,
           "vars": ["mwd", "mdww", "mdts"],
           "layout": "0:s_mwd 1:c_mwd 2:s_mdww 3:c_mdww 4:s_mdts 5:c_mdts 6:u10 7:v10"},
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print('E2 Complete')
