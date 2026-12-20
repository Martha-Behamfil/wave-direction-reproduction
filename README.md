# Wave-direction estimation and forecasting

**Version 3.0.0 · Ocean Engineering · OE-D-26-13039**

## 1. Study and scope

This release accompanies *Multi-lead-time wave-direction estimation and forecasting using seasonal priors and spatiotemporal information*. It covers the South China Sea and the US West Coast. The main workflow reconstructs reported comparisons from signed error totals, matched predictions and validation records. It can also rebuild both ERA5 time axes and refit the long-lead sensitivity cases. Forecast errors against ERA5 and against in situ observations have different references. The numerical comparisons use circular mean absolute error (MAE) in degrees.

[PDF guide](README.pdf) · [Execution guide](docs/REPRODUCTION.md) · [Checks and tolerances](docs/VERIFICATION.md) · [Table and figure index](docs/figure_table_index.csv)

## 2. Availability and use

The source tree contains the evaluation records, small model assets and documentation. Download **all nine ZIP assets** for the raw-input and checkpoint workflows. Use the assets supplied with this version on GitHub Releases or Zenodo. Either distribution provides the same nine files. The GitHub-generated source archives contain the repository tree. Choose one source format.

The authors permit reproduction and verification under [LICENSE](LICENSE). See [data attribution](RIGHTS_AND_ATTRIBUTION.txt) and [third-party notices](docs/THIRD_PARTY.md) for provider-specific terms.

## 3. Data inventory

| Files | Contents |
|---|---|
| `era5-south-china-sea-01.zip` through `-05.zip` | Five independent archives of South China Sea wave and wind fields |
| `era5-us-west-coast.zip` | West Coast ERA5 fields |
| `historical-ecmwf-and-frozen-observations.zip` | Historical ECMWF wave-direction messages. The matched observations are in the source tree. |
| `verified-dl-checkpoints.zip` | 159 previously released deep-learning checkpoints |
| `revision3-checkpoints.zip` | 66 checkpoint paths for the third revision, including shared states and 16,000-step references |
| `data/`, `evidence/`, `revision3/` | NDBC observations, Datawell extracts, paired errors, validation curves, masks and model inputs |

See [file sizes and hashes](data/release_assets.json), [data sources](docs/source_catalogue.csv), [field definitions](docs/codebook.csv), [acquisition instructions](docs/DATA_ACCESS.md) and [period corrections](docs/period_corrections.csv). The nine archives total 12.63 GB. Allow at least 40 GB of free space for the archives, installation and raw-axis workflow. Training storage depends on the chosen route.

## 4. Environment

Use Python 3.13.5 in a fresh virtual environment. Run the following commands at the repository root. On Windows, [the full lock file](requirements-cpu-lock-windows.txt) records the reference environment.

```sh
python -m pip install -r requirements-cpu.txt
```

The main workflow uses CPU packages. The checkpoint and training commands additionally use PyTorch 2.11.0. The GRIB check uses a separate Python 3.12 environment with ecCodes 2.50.0. See [execution details](docs/REPRODUCTION.md) and [runtime measurements](docs/VERIFICATION.md).

## 5. Programs

- `reproduce.py` runs the integrity checks, statistics, table checks and plots. `install_data.py` checks archive and member hashes before use.
- `revision3/short.py` reconstructs the 21 stopping decisions and the paired short-lead comparisons. `revision3/field.py` evaluates the 14 matched hours in three observation windows.
- `revision3/fit_long.py`, `extend.py`, `stats.py`, `season.py`, `diagnostic.py` and `compare.py` run the raw-axis sensitivity analysis in that order.
- `revision3/paper.py` checks printed values. `revision3/plots.py` renders the revised panels.
- `revision3/replay.py` reloads fitted networks on prepared examples. `revision3/training/train.py` fits a new short-lead model. These are separate workflows.

## 6. Reproduction steps

1. Extract the source ZIP or clone the versioned repository. Keep the nine asset ZIPs intact in a sibling folder named `release-assets`. For a flat Zenodo download, place the nine ZIPs in that folder after extracting the source ZIP. Paths may also be passed directly to `--assets`.
2. Choose one command. The first uses the source tree alone. The second also installs the archives, rebuilds the axes, checks selected forecasts and repeats the long-lead analysis.

```sh
python -X utf8 reproduce.py
python -X utf8 reproduce.py --assets ../release-assets --rebuild-axes
```

3. Inspect `output/reproduction_report.json`, `output/logs/`, `output/revision3/table_checks.json` and the tables and figures under `output/`. Use a fresh `--output` directory for a separate run. The default long-lead comparison uses archived records. The raw-axis route checks regenerated records against those references.

See [model evaluation and training](docs/REPRODUCTION.md) for commands and [verification criteria](docs/VERIFICATION.md) for the 1, 3 and 6 h forecasts.

## 7. Figure and table index

The [index](docs/figure_table_index.csv) maps paper items to scripts and files. The 15 numbered figures include six supplied maps or diagrams and nine numerical plots. Figures 8 and 14 each have an additional panel. [Reference tables](reference_tables/) contain the current display values. Base statistical checks use the earlier layouts in `evidence/base_layout/`. Revision-specific comparisons are recorded separately in `output/revision3/`.

## 8. Citation

Please cite the paper and this version of the research materials. Use [CITATION.cff](CITATION.cff) for author names and the version.

Fu, C., Hua, X., Guo, W., Cui, X., Shan, N. & Yang, Q. *Multi-lead-time wave-direction estimation and forecasting using seasonal priors and spatiotemporal information*. Ocean Engineering manuscript OE-D-26-13039.

Fu, C. et al. *Research materials for Multi-lead-time wave-direction estimation and forecasting using seasonal priors and spatiotemporal information*. Version 3.0.0. [Project repository](https://github.com/Martha-Behamfil/wave-direction-reproduction).
