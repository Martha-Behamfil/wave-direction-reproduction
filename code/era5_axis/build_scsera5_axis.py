"""Rebuild the South China Sea ERA5 feature axis from paired half-year NetCDFs."""

import argparse
import os
import json
from pathlib import Path

import numpy as np
import xarray as xr


START = np.datetime64("2001-01-01T00", "h")
STOP = np.datetime64("2026-06-26T08", "h")


def open_netcdf(path):
    if os.name == "nt" and not str(path.resolve()).isascii():
        # Some Windows netCDF4 builds fail on Unicode HDF5 filenames.
        import netCDF4
        source = netCDF4.Dataset(path.name, mode="r", memory=path.read_bytes())
        return xr.open_dataset(xr.backends.NetCDF4DataStore(source))
    return xr.open_dataset(path)


def hours(dataset):
    name = "time" if "time" in dataset.dims else "valid_time"
    values = np.asarray(dataset[name].values, dtype="datetime64[ns]")
    if not np.array_equal(values, values.astype("datetime64[h]")):
        raise ValueError(f"Non-hourly timestamps in {dataset.encoding.get('source')}")
    return name, values


def positions(dataset, name, coordinate):
    actual = np.asarray(dataset[name].values)
    indices = np.abs(actual[None, :] - coordinate[:, None]).argmin(axis=1)
    if not np.array_equal(actual[indices], coordinate):
        raise ValueError(f"Incompatible ERA5 {name} grid")
    return indices


def build(data, out, first_period=False):
    cutoff = np.datetime64("2001-07-01T00", "h") if first_period else STOP
    axis = np.arange(START, cutoff, dtype="datetime64[h]").astype("datetime64[ns]")
    out.mkdir(parents=True, exist_ok=True)
    with open_netcdf(data / "WAVES/2001_1-6_waves.nc") as sample:
        wf, available = hours(sample)
        select = (available >= START) & (available < np.datetime64("2001-07-01T00"))
        ocean = np.isfinite(sample["swh"].transpose(wf, "latitude", "longitude").values[select]).any(axis=0)
        lat = np.asarray(sample["latitude"].values)
        lon = np.asarray(sample["longitude"].values)
    if int(ocean.sum()) != 563:
        raise ValueError(f"Expected 563 ocean points, found {ocean.sum()}")

    temporary = out / "feat.partial.npy"
    feat = np.lib.format.open_memmap(temporary, mode="w+", dtype="float32", shape=(len(axis), 563, 8))
    n = 0
    for year in range(2001, 2027):
        for half, first_month, next_month in (("1-6", 1, 7), ("7-12", 7, 1)):
            first = np.datetime64(f"{year}-{first_month:02d}-01T00", "h")
            last = np.datetime64(f"{year + (next_month == 1)}-{next_month:02d}-01T00", "h")
            if first >= cutoff:
                break
            required = axis[(axis >= first) & (axis < last)]
            stem = f"{year}_{half}"
            with open_netcdf(data / "WAVES" / f"{stem}_waves.nc") as wave, \
                 open_netcdf(data / "WIND" / f"{stem}_wind.nc") as wind:
                wdim, w = hours(wave)
                udim, u = hours(wind)
                wsel = np.isin(w, required)
                usel = np.isin(u, required)
                if not np.array_equal(w[wsel], required) or not np.array_equal(u[usel], required):
                    raise ValueError(f"Missing, duplicate or out-of-order ERA5 hours in {stem}")
                if not np.array_equal(lat, wave["latitude"]) or not np.array_equal(lon, wave["longitude"]):
                    raise ValueError(f"ERA5 wave grid changed in {stem}")
                iy, ix = positions(wind, "latitude", lat), positions(wind, "longitude", lon)
                block = np.empty((len(required), 563, 8), dtype=np.float32)
                for variable, channel in (("mwd", 0), ("mdww", 2), ("mdts", 4)):
                    a = wave[variable].transpose(wdim, "latitude", "longitude").values[wsel][:, ocean].astype(np.float32)
                    radians = np.deg2rad(a)
                    block[:, :, channel] = np.sin(radians)
                    block[:, :, channel + 1] = np.cos(radians)
                for variable, channel in (("u10", 6), ("v10", 7)):
                    a = wind[variable].transpose(udim, "latitude", "longitude").values
                    block[:, :, channel] = a[usel][:, iy][:, :, ix][:, ocean].astype(np.float32)
                feat[n:n + len(required)] = block
                n += len(required)
            print(f"{stem}: {n}/{len(axis)} hours", flush=True)
    if n != len(axis):
        raise ValueError(f"Rebuilt {n} of {len(axis)} required hours")
    feat.flush()
    del feat
    temporary.replace(out / "feat.npy")
    np.save(out / "times.npy", axis)
    np.save(out / "year.npy", (axis.astype("datetime64[Y]").astype(int) + 1970).astype(np.int16))
    np.save(out / "month.npy", (axis.astype("datetime64[M]").astype(int) % 12 + 1).astype(np.int8))
    metadata = {"T_total": n, "n_ocean": 563, "feat": 8, "vars": ["mwd", "mdww", "mdts"],
                "layout": "0:s_mwd 1:c_mwd 2:s_mdww 3:c_mdww 4:s_mdts 5:c_mdts 6:u10 7:v10"}
    (out / "meta.json").write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-period", action="store_true", help="Only verify January–June 2001")
    args = parser.parse_args()
    build(args.raw, args.out, args.first_period)
