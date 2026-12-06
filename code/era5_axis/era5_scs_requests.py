"""Write the two-stream CDS request specifications for the South China Sea ERA5 inputs."""

import argparse
import calendar
import json
from pathlib import Path


DATASET = "reanalysis-era5-single-levels"
STREAMS = {
    "WAVES": ("waves", ["significant_height_of_combined_wind_waves_and_swell", "mean_wave_direction",
                        "mean_direction_of_wind_waves", "mean_direction_of_total_swell"]),
    "WIND": ("wind", ["10m_u_component_of_wind", "10m_v_component_of_wind"]),
}


def requests():
    for year in range(2001, 2027):
        for month in range(1, 13):
            if year == 2026 and month > 6:
                break
            n_days = calendar.monthrange(year, month)[1]
            half = "1-6" if month <= 6 else "7-12"
            for directory, (suffix, variables) in STREAMS.items():
                request = {
                    "product_type": ["reanalysis"],
                    "variable": variables,
                    "year": [str(year)],
                    "month": [f"{month:02d}"],
                    "day": [f"{d:02d}" for d in range(1, n_days + 1)],
                    "time": [f"{h:02d}:00" for h in range(24)],
                    "data_format": "netcdf", "download_format": "unarchived",
                    "area": [20, 100, 10, 120],
                }
                yield {"dataset": DATASET, "request": request,
                       "monthly_file": f"{directory}/{year}_{month:02d}_{suffix}.nc",
                       "half_year_file": f"{directory}/{year}_{half}_{suffix}.nc"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    with options.out.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(list(requests()), out, indent=2)
        out.write("\n")
