# Replay the original deep-learning weights

This example loads original checkpoints and recomputes the circular mean absolute error on the first held-out issue at 00:00 UTC on 1 January 2025, across the complete 563-point South China Sea grid. It matches counts and scores to the archived run records. The supplied feature arrays come from the original experiment-specific inference inputs. The test does not require the original ERA5 archives or the large history cache.

Use Python 3.13.5, NumPy 2.1.3 and PyTorch 2.11.0. Install `numpy==2.1.3` and the PyTorch build for your device. The reference environment used the CUDA 12.8 build, installed with `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`. The release uses CUDA for the complete matrix check and also includes a CPU check of three representative models.

From the directory containing this README, run the following command with the downloaded checkpoint asset.

```sh
python -X utf8 verify_portable_checkpoints.py --weights-zip path/to/verified-dl-checkpoints.zip --device cuda
```

Use `--device cpu` on a machine without a CUDA device. To check one run on a CPU, add `--only short_tx_dlinear_s42`. The JSON output records the tolerance, run coverage and per-lead results. Full credit requires every requested weight to match its original checksum, load strictly and reproduce its archived sample count and score. The default circular MAE tolerance is 0.001 degrees.

The model definitions were extracted from the repository's English reference source without changing their mathematical operations. The Autoformer attention code retains the accompanying upstream licence. This fixture checks inference at a fixed issue. The repository's primary replay command independently checks the full-window statistical tables from the deposited sufficient records.
