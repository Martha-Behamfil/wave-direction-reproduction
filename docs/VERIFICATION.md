# Verification scope

| Evidence | Replay level |
|---|---|
| South China Sea and U.S. West Coast ERA5 | Build from original files and compare array SHA-256. Both rebuilt axes match their study references. |
| South China Sea and West Coast validation tables, confidence intervals and Holm decisions | Recompute using paired reference predictions or archived per-issue error sums, paired masks and sample counts. |
| Datawell table | Recompute the results for 14 matched hours from the included instrument extracts and frozen paired forecasts. See the [Datawell README](../data/datawell/README.md) for the standalone command. |
| West Coast model | Recompute 210 fixed predictions, 42 additional station-time-lead predictions and a 24-issue ERA5 grid probe from the rebuilt axis. |
| Historical ECMWF | Decode and verify all 1,770 GRIB2 messages and 8,850 nearest-gridpoint values using the separate ecCodes 2.50.0 environment. A total of 7,747 evaluations enter the common comparison. |
| Figure sources | Regenerate nine numerical figures and provide the six archived maps or diagrams. |
| Deep-learning checkpoints | All 159 originals match their accepted checksums, load strictly and replay fixed held-out forecasts from the original input pipeline. The portable example repeats the first-issue check using prepared feature arrays. |
| Retraining | Training code and configurations are included. Full independent retraining of the matrix was outside the release verification. |

The standalone command puts logs in `output/logs/`, per-family statistical ledgers in `output/statistics/`, the table checks and manuscript-layout CSVs in `output/tables/`, figures in `output/figures/` and the run report at `output/reproduction_report.json`.

`acceptance/v2_1_0_paper_replay.json` records the v2.1.0 check of 1,630 numerical positions in 18 tables. `acceptance/release_replay.json` also records the 2,051 resampling rows and the raw-source checks. `acceptance/release_raw_replay.json` records the one-command run from source archives. `acceptance/resource_measurement.json` records the command's sampled memory usage and runtime in the reference environment.

The original statistical ledger used a combined Holm family for 77 short-window comparisons. The paper describes 70 short deep-learning comparisons and seven separate short climatology comparisons. The replay reports the archived values and also calculates the two families separately in `short_declared_separate_holm.csv`. The Holm significance decisions at 0.05 agree for all block lengths. Numerical adjusted p-values can differ.

Reference outputs are for verification. Do not use test outcomes to select settings for new training.

The statistical ledgers store signed error sums and counts by issue. The replay recalculates differences, confidence intervals and multiplicity adjustments from these totals. Where a ledger contains only differences, the absolute model and comparator MAEs come from its archived summary. For Table 9(b), the replay recalculates both MAEs and the paired intervals from the released sample-level predictions. Figure 10(b) uses the three fixed noise realisations at each amplitude, averaged from the released error totals.
