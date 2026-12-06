# Wave-direction estimation and forecasting

Research materials for *Multi-lead-time wave-direction estimation and forecasting using seasonal priors and spatiotemporal information*, Ocean Engineering manuscript OE-D-26-13039, second revision. The [PDF README](README.pdf) describes the data, software and checks in eight sections.

## Run the published numerical checks

Use Python 3.13.5 in a fresh environment. From the repository root run

```sh
python -m pip install -r requirements-cpu.txt
python -X utf8 reproduce.py
```

The full dependency lock for the tested Windows environment is `requirements-cpu-lock-windows.txt`.

The command checks the repository manifest, runs the 210-value CPU inference fixture, replays the South China Sea buoy results from source records, recomputes the paired statistics and verifies the numerical tables. It writes all 15 figures to `output/figures/`. Nine are redrawn from the study inputs and six cartographic or illustrative figures are copied from their versioned originals. The 15 English manuscript graphics are in `reference_figures/manuscript/en/`. See the [v2.1.0 numerical replay report](acceptance/v2_1_0_paper_replay.json) and the [figure and table index](docs/figure_table_index.csv). Run `python -X utf8 reproduce.py --quick` for a standard-library-only check.

## Rebuild the raw ERA5 inputs

Obtain the data archives from the associated GitHub Release. Download them into a sibling `release-assets` directory, or pass the path explicitly to `install_data.py`.

```sh
python -X utf8 reproduce.py --assets ../release-assets --rebuild-axes
```

The installer verifies each archive and source file against [the release manifest](data/release_assets.json). The raw ERA5 rebuild checks both regional axes against the study arrays, then runs South China Sea and West Coast prediction checks. Allow 40 GB for the GitHub download, extracted data, axes and outputs. Keeping a copy of the outer distribution ZIP requires a further 13 GB. Model training and the h10 feature cache require additional space. [The data access guide](docs/DATA_ACCESS.md) links to the original providers.

To verify the original ECMWF source fields, install ecCodes 2.50.0 with its native library and run `python -X utf8 code/regional/verify_ecmwf_grib.py` after installing the assets. This reproduces the five nearest-gridpoint values for each forecast message and checks them against the archived evaluation keys.

## Reproduce from fitted models or retrain

The [execution guide](docs/REPRODUCTION.md) lists the task-specific entry points. The release includes all 159 original deep-learning checkpoints and the evaluation records needed to reproduce the numerical tables, intervals and decisions. Full independent retraining of every run is outside the verification reported here. The training scripts and the archived workstation drivers are retained with their configurations and provenance. See [verification details](docs/VERIFICATION.md).


### Independently replay the original checkpoint outputs

Install NumPy and PyTorch as described in the [checkpoint replay guide](examples/dl_checkpoint_replay/README.md). From the repository root, use the checkpoint asset downloaded from the GitHub Release.

```sh
python -X utf8 examples/dl_checkpoint_replay/verify_portable_checkpoints.py --weights-zip ../release-assets/verified-dl-checkpoints.zip --device cuda
```

Use `--device cpu` on systems without CUDA. The example verifies the weight digests and recomputes circular MAE for all reported leads at the first held-out issue. It uses the bundled prepared feature arrays. The [release acceptance record](acceptance/checkpoint_replay_summary.json) also reports the three-issue replay against the original inputs. The default numerical replay remains available as `python -X utf8 reproduce.py`.

### Replay the seven fitted South China Sea short-lead forecasts

After rebuilding the axes, run the following command from the repository root. It constructs the inputs from the South China Sea axis, loads the fitted heads, applies the 6 h residual correction, and compares 21 issue-level circular MAEs with the published error sums. The three test issues cover 563 grid points at each lead.

```sh
python -X utf8 code/scs/replay_short_heads.py --axis output/axes/scs
```

## Attribution and citation

See [CITATION.cff](CITATION.cff), [the repository terms](LICENSE), [the data attributions](RIGHTS_AND_ATTRIBUTION.txt) and [third-party code notices](docs/THIRD_PARTY.md).
