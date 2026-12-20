# Execution guide

## Current release

Use **Python 3.13.5** at the extracted source root. Activate one environment per workflow. Install the CPU requirements as described in the [README](../README.md). Run commands without Python optimisation so that numerical assertions remain active.

```sh
python -X utf8 reproduce.py --assets ../release-assets --rebuild-axes
```

The nine archives are checked against `data/release_assets.json` and installed into their registered paths. The source-only alternative is `python -X utf8 reproduce.py`. The option `--quick` runs manifest and selected point checks. Numerical figures use 300 dpi by default. The full output structure and the precision of the comparisons are described in [VERIFICATION.md](VERIFICATION.md).

### Replay from fitted weights

For GPU execution add `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`. For CPU use `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`. Run these checks after installing the assets.

```sh
python -X utf8 revision3/replay.py --device cpu
python -X utf8 examples/dl_checkpoint_replay/verify_portable_checkpoints.py --weights-zip ../release-assets/verified-dl-checkpoints.zip --device cpu
```

Use `--device cuda` for GPU inference. The R1 check also runs the CPU reference and disables TF32 for CUDA inference. The command saves reports in `output/checkpoint_replay/`. Use `three_lead_pass` for the 1, 3 and 6 h model checks. The optional `--strict-all` flag applies the acceptance rule to every output and historical comparison. See [verification criteria](VERIFICATION.md).

### Start a new short-lead fit

Run the following from the root after rebuilding the axes. Choose a new output directory for each invocation. The first example uses two training batches and a small validation subset. The second starts a full run.

```sh
python -X utf8 revision3/training/train.py --arch gru --seed 42 --protocol early --smoke --out output/smoke-gru42
python -X utf8 revision3/training/train.py --arch gru --seed 42 --protocol early --out output/fit-gru42
```

After installing the assets and rebuilding the South China Sea axis, check a stored model on the first and last issue of each study lead. Use the second command after the full training example to evaluate a new model on every eligible issue.

```sh
python -X utf8 revision3/training/evaluate.py --checkpoint revision3/R4/weights/gru__s42/best.pt --probe --out output/gru-probe
python -X utf8 revision3/training/evaluate.py --checkpoint output/fit-gru42/best.pt --out output/gru-full
```

Keep `validation.json` next to a newly trained checkpoint. A smoke-test checkpoint requires `--probe`. Omit this flag for a full evaluation of a study checkpoint. This script constructs features on demand unless given a base cache. The endpoint checks and fitting tests are recorded in [the probe results](../acceptance/revision3_fit_probes.json).

Options for `--arch` are `gru`, `itrans`, `tcn`, `bilstm`, `dlinear`, `lstm` and `patchtst`. Use seeds 42, 43 and 44 separately. The default axis is `output/axes/scs`. Pass `--axis` if the output location differs. Features are constructed on demand unless a compatible base h10 cache is provided with `--cache`. Optional cache construction is described below.

- `five-year` uses the five-year seasonal reference for 16,000 steps.
- `matched` uses the 2001–2023 reference for 16,000 steps.
- `early` uses the 2001–2023 reference with a 32,000-step ceiling. Validation occurs every 250 steps. At step 16,000 the patience clock starts with the lowest score so far. It resets when the cumulative decrease from the current anchor reaches 0.001 degrees. After 4,000 steps without a reset training stops. Selection always retains the minimum score, including smaller improvements.

The script saves `validation.json` and `best.pt` and checks the selected checkpoint by reloading it. It starts a new fit. The study used nine resumed runs and twelve restarts. Table 7(g) measures the extension effect against the first 16,000 steps of the same trajectory, including for TCN. To check the published full-window metrics use `reproduce.py`, which retains the archived keys and predictions. Device kernels, restart behaviour and feature arithmetic can affect fresh trajectories.

### Training devices and input provenance

The smoke test defaults to CPU. Full training uses CUDA when available. To select a device, pass `--device cpu` or `--device cuda`. On Windows, CUDA runs use native PyTorch recurrent operations for GRU, LSTM and BiLSTM. Use `--native-rnn` on other systems to select that backend. The study used default CUDA settings with cuDNN TF32 enabled, matrix multiplication TF32 disabled and deterministic algorithms disabled.

The default training route computes features on demand. The full-period M0 table is in `revision3/models/scs/m0_table.npz`. The 24 replacement features occupy zero-based columns 279 to 302. The stored job cache signature and the overlay provenance signature identify different historical records. Their equivalence is unconfirmed. Neither identifier is required for the on-demand route. The optional [cache builder](../code/dl_short_residual/build_cache.py) generates its signature as the SHA-256 of the sorted-key JSON representation of its source digests. Use only blocks produced together by that builder and their own config.json.

### Four-fold validation

For an independent M5 calculation, set `ERA5_DATA` to the installed `data/raw/era5_scs` directory, which contains WAVES and WIND. Run `python -X utf8 code/m5_four_folds/C3_replay_m0_fixed.py f1`, then repeat with f2, f3 and main. Read the M0/D/mwd entry in val_selection from each fold's JSON file under m5_results. Compare the half-year and candidate means with [the supporting CSV](../revision3/reference/m5_validation_by_half.csv). These are separate from the pooled test errors.

### External forecast messages

Use a separate Python 3.12 environment with the native ecCodes library and `requirements-grib.txt`. After asset installation, run `python -X utf8 code/regional/verify_ecmwf_grib.py`. This checks 1,770 archived messages at five stations. See [DATA_ACCESS.md](DATA_ACCESS.md) for provider routes.

## Base workflows and historical research entry points

The following task-specific references describe the earlier experiments retained in this release. Use the commands above for the revised seven-architecture comparisons.


Use a fresh work directory for generated arrays, checkpoints and model selection. The fast checks need no training data. For training, use the data layouts in `DATA_ACCESS.md`. Paths below refer to the extracted archive root. Set the stated variables in the shell before executing a training route. The reported comparisons use frozen validation keys where specified; keep test-period evidence out of fitting and selection.

| Workflow | Entry points and inputs |
|---|---|
| South China Sea ERA5 | Generate the CDS requests with `python code/era5_axis/era5_scs_requests.py --out scs_cds_requests.json`. After retrieving and preparing the NetCDF streams, run `python code/era5_axis/build_scsera5_axis.py --raw <raw-dir> --out <work-dir>/e2_data`. The published axis includes 223,376 hours × 563 points × 8 channels. `configs/scs_axis` includes the original time and grid definitions. |
| South China Sea short residual baselines | Set `ERA5_DATA` to the NetCDF directory, `PAPER_SCS_WORK` to `<work-dir>` and `PAPER_H10_CACHE` to `<work-dir>/h10_cache`. Rebuild the h10 blocks with `python code/dl_short_residual/build_cache.py --project <work-dir> --cache <work-dir>/h10_cache` (Windows and approximately 175 GB scratch space). The program uses the research feature extractor and a frozen auxiliary table. Run `python code/dl_short_residual/r5_train.py --run-all` for three architectures × three seeds and `python code/dl_short_residual/r5_eval.py` for the paired 1, 3 and 6 h full-window scores. `--arch dlinear --seed 42 --smoke --steps 1` checks training, checkpoint selection and reload. `PAPER_H10_CONFIG` may point to a separate cache configuration for a pre-existing cache. |
| Contemporaneous M5 and analytical M3 | `python code/m5_four_folds/C3_replay_m0_fixed.py <main|f1|f2|f3>` fits and tests M5 with the fold-specific M0 validation comparator and records the analytical M3 chain. `T4_replay_e1full_v2.py <fold> m3` runs the archived M3-base lineage. Set `ERA5_DATA` and optionally `PAPER_M5_OUT`. The archived T4 comparison reads the bundled 2019–2023 table, with `PAPER_M5_LEGACY_M0` available as a path override. The reference scores and paired hourly errors are under `evidence/scs_m5/`. |
| South China Sea 6 h correction | After rebuilding the axis and h10 cache, set `PAPER_SCS_AXIS` to the `e2_data` directory if it differs from `./scs_work/e2_data`, and `PAPER_H10_CACHE` as above. `python code/scs/run_r3_clean_6h.py --probe` replays the four arms at 96 frozen keys. Without `--probe`, the code gathers the training and validation h10 rows from the cache, applies the training-period M0/EOF overlay, fits the component heads and runs forward evaluation. The release uses the same keys and gathers their inputs from the cache instead of shipping two full intermediate feature matrices. |
| Remaining long and short baselines | `code/dl_controller_training/`, `code/dl_current/` and `code/dl_tail/` hold the direct and residual-on-M0 training and evaluation implementations, including tail treatment. `code/dl_reference/` contains the shared runner and `docs/dl_reference_commands.md` records its invocation. Shared validation configurations and source hashes are included. The execution snapshots can require local data/output bindings. |
| Proposed linear and long leads | `code/scs_proposed/` contains the head-fitting and evaluation scripts for the South China Sea designs. `code/scs/` contains the full-training-period climatology, overlay builder, long-lead refits and wind sensitivity. `code/regional/` contains the corresponding West Coast raw-axis, preprocessing, fitting and inference scripts. |
| Classical baselines, field validation and uncertainty | `code/classical/`, `code/field_observations/`, `code/statistics/`, and `code/statistics_review/` contain the respective calculation scripts. The quick checker uses the included paired records directly. |

The `local_inputs/P…` strings in archival scripts stand for original local file or directory paths. The mapping file in `configs/` lists the original terminal names to assist relocation. The dedicated axis, short-residual, M5 and 6 h entry points above expose external paths directly. Install PyTorch for the deep-learning scripts; the short smoke check was run with PyTorch 2.11.0 and `PAPER_DEVICE=cpu`. The default training entry uses a visible CUDA device when available. PyTorch and CUDA version, floating-point summation, and feature-cache construction can affect the last digits when retraining. The numerical reference files are intended for checking results, not selecting an alternative model against the test years.

## Short-lead coefficients and long-lead deep-learning training

**South China Sea ridge coefficients.** The released fitter `code/scs_proposed/r3_head_refit.py` accumulates one Gram matrix over the five target masks at 6, 12, 24, 48 and 72 h, and a separate response cross-product for each lead. Across the 46 training half-years the masks agree at all 7,749,132 eligible issue-grid keys per lead. The stored fit therefore solves `(5 X'X + lambda I) W = X'Y_lead` for each grid point. If implementing with a single-lead Gram matrix, use `lambda/5` and divide the resulting coefficient matrix by five to obtain the stored scale. The common scale cancels when decoding the sine and cosine to a direction. The selected stored penalties in lead order are 1, 100, 100, 200 and 100. This convention applies to these five linear heads only. The 1 h and 3 h heads have separate fits.

To fit a long-lead pair with the selected full-period climatology, first set `PAPER_SCS_AXIS` to the rebuilt South China Sea axis, `PAPER_SCS_WORK` to a fresh work directory and `PAPER_H10_CONFIG` to the generated cache configuration. The original worker family additionally uses `PAPER_H10_CACHE` for the directory containing the feature blocks. `configs/dl_shared/training_assignments.csv` identifies the trainer for each model.

```sh
python code/dl_controller/controller_r2_pilot.py --new-m0 --arch gru --group long --seed 42 --steps 8000
python code/dl_current/r3_train_v2.py --group long --arch dlinear --target residual_m0 --seed 42 --steps 8000 --val-every 250
```

The first command fits both the direct and the M0-residual GRU. The second fits one DLinear arm. For its paired counterpart, use `--target direct` with the same group and seed. The readers use 4,096 archived validation keys for each group. For the stored weights and test inputs, the portable checkpoint example below can be used independently of these fitting commands.

## Table 9(b): paired analysis-wind diagnostic

The 6 h and 24/72 h joint-ridge workflows are in `code/target_wind/`. These use ERA5 target-time analysis wind as a diagnostic condition. Neither workflow evaluates operational target-time wind.

`python code/target_wind/r17_joint_6h.py review_outputs/target_wind_6h --axis <work-dir>/e2_data/feat.npy`

`python code/target_wind/r17_joint_ridge.py review_outputs/target_wind_24_72h --axis <work-dir>/e2_data/feat.npy`

Use new output directories. Both entries accept `--smoke`. Compare with the three frozen reports and matched predictions in `evidence/target_wind/`. The fitting routines consume the rebuilt raw axis.

## Standalone release commands

Run `python -X utf8 reproduce.py` from the repository root. For the original ERA5 input rebuild, first run `python -X utf8 install_data.py --assets ../release-assets`, then run `python -X utf8 reproduce.py --rebuild-axes`. To replay the West Coast predictor against an independently built axis, run `python code/regional/evaluate_frozen_west.py --axis output/axes/west --out output/west --probe`. Remove `--probe` for the full forward evaluation. For a CUDA 12.8 GPU runtime, the stored runs used PyTorch 2.11.0, installed with `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`. The historical launchers ending in `_workstation_archive.py` preserve provenance. Their supported standalone equivalents are the scripts without that suffix.

## Portable checkpoint inference

For the proposed South China Sea forecasts at 1, 3, 6, 12, 24, 48 and 72 h, run `python -X utf8 code/scs/replay_short_heads.py --axis output/axes/scs` after the raw-axis build. The script uses the original selected weights, including both fitted residual trees at 6 h. Three test issues and all 563 grid points give 11,823 forecasts and 21 issue-level MAEs. See `acceptance/scs_short_heads_probe.json` for the reference comparison.

The `examples/dl_checkpoint_replay` example loads the 159 original checkpoint states from the Release asset. It reproduces a held-out issue over the full grid for every run using prepared feature arrays. From the repository root, run `python -X utf8 examples/dl_checkpoint_replay/verify_portable_checkpoints.py --weights-zip ../release-assets/verified-dl-checkpoints.zip --device cuda`. Use `--device cpu` for a CPU run. The example README, fixed reference scores and acceptance record document the sample, hashes and tolerance.
