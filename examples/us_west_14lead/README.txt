U.S. West Coast raw-history inference fixture for all 14 lead times

From the repository root, run:
  python -X utf8 examples/us_west_14lead/portable_newregion14_inference.py

Requires NumPy, pandas, xarray and LightGBM. The fixture runs on a CPU and needs no credentials or large feature cache.

The example verifies 210 predictions at three issue times, five grid points and 14 leads. It uses 169 hours of historical fields to construct h9 and h10 features, applying frozen climatology and EOF preprocessing from the original E23 workflow. The reference predictions come from independently scored full-window arrays. The inference check uses no future observations.

The 1 and 3 h leads use 271 h9f features. The 6–72 h forecasts use h10, including the frozen 6 h residual model. Leads from 120 h to 180 d use the regional slow11 features. The models were fitted on 2019–2023, selected in 2024 and applied to the test set with fixed parameters. This small example uses frozen preprocessing.
