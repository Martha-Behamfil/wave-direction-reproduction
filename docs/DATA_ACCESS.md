# Data access

## South China Sea ERA5

Use [ERA5 hourly data on single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview), reanalysis, hourly UTC, January 2001 to June 2026, with north/west/south/east bounds 20° N, 100° E, 10° N, 120° E. Download wave and wind variables separately to retain their respective grid resolutions. Use `swh`, `mwd`, `mdww` and `mdts` for waves at 0.5°, and `u10`, `v10` for wind at 0.25°. `code/era5_axis/era5_scs_requests.py` writes monthly CDS request specifications. The legacy download script was unavailable, so the request specifications were reconstructed from the actual source files and official catalogue. The local acceptance used the original study NetCDFs. A new retrieval may differ from the historical input version.

Organise each stream in `WAVES/` and `WIND/`, using the same half-year names as `configs/scs_axis/source_netcdf_inventory.csv`, for example `WAVES/2001_1-6_waves.nc` and `WIND/2001_1-6_wind.nc`. When downloading months, concatenate within each half-year in chronological order on the time coordinate before running the builders. Use `time` as the name of that dimension and keep the native grid. The South China Sea archive cuts the feature time axis at 26 June 2026, 07:00 UTC. The axis builder enforces this cutoff even if the final monthly download contains additional hours. For exact input alignment, compare rebuilt `times.npy`, `year.npy`, `month.npy` and `feat.npy` to `configs/scs_axis/verification.json`.

## U.S. West Coast ERA5 and NDBC

Use the same CDS dataset and variables, from January 2019 to June 2026, with north/west/south/east bounds 41° N, 132° W, 32° N, 117° W. See the regional source workflow and the frozen fixture. Public wave spectra and directional moments for stations 46013, 46042, 46059, 46025 and 46026 are available from [NOAA NDBC Historical Data](https://www.ndbc.noaa.gov/data/historical/). Use the documented spectral mean-direction convention. The paired station observations and source masks used in the reported comparisons are included under `evidence/`.

## Datawell and ECMWF

The Datawell extracts, recorded quality decisions and 14 matching hours are in `data/datawell/` and `evidence/datawell/`. The documented analysis uses original directional records for those observation windows.

Install the historical ECMWF GitHub Release asset with `python -X utf8 install_data.py --assets ../release-assets --groups ecmwf`. The 1,770 GRIB2 fields are installed under `data/ecmwf/mwd_grib2/`. `data/ecmwf/forecast_inventory.csv` identifies the source messages and `data/ecmwf/paired_observations.csv` identifies the evaluation keys. The default command already includes the frozen paired values. Download a new forecast only when reproducing a different time period. See [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data).

## GEBCO 2023

The deposited PNG files preserve the two finished study maps. The source bathymetry is available from the [GEBCO 2023 grid and data-access page](https://doi.org/10.5285/f98b053b-0cbc-6c23-e053-6c86abc0af7b).
