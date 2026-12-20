# Verification scope

## Current paper

The default command reconstructs comparisons using the archived predictions and error totals. Its source-only checks read the long-lead reference ledgers. With `--rebuild-axes`, the command builds both time axes, checks their array digests, refits long-lead cases and compares twelve output ledgers with the reference files. Detailed checks are recorded in `output/logs/`.

- Short leads. The 2,099 validation records determine 21 stopping decisions. Four families of 21 comparisons at each of three block lengths yield 252 statistics. The resampling code uses 200,000 draws with the seed specified in `revision3/short.py`.
- Long leads. Table 6(b) lists the selected penalty first, then 0.025 and 50,000. For the US West Coast at 180 d the corresponding validation errors are 23.385194, 23.506481 and 27.212054 degrees.
- Observation windows. Tables 11(f–g) use 14 target hours in three windows. The dispersion in 11(g) describes resampling of those windows. Table 10(d) uses the equally weighted mean of the January-June and July-December validation-file circular MAEs for each fold. The first minimum over the ordered grid 1, 5, 25 selects the penalty. [Half-year scores](../revision3/reference/m5_validation_by_half.csv) include the pooled alternative for comparison. The two rules select 5, 1, 1 and 1 in these four folds. The table check verifies the half-year calculation against the recorded candidates.
- Table checks. `revision3/paper.py` compares printed values with results for Tables 6(b), 7(e–g), 10(c–d), the continuation of 11(b) and 11(g). Counts in `table_checks.json` are comparisons, including repeated quantities. The base layout checks below use a different set of records.
- Run time. The source-only command took 65.76 s on one Windows system with Python 3.13.5. The peak sampled sum of process working sets was 590 MiB at 0.2 s intervals. This measurement excludes data installation, axis reconstruction and model fitting. The separate installation and raw-axis run took 461.67 s, including table checks and rendering. See [the raw-axis report](../acceptance/revision3_main.json) and [source-only report](../acceptance/revision3_source_only.json). Each run writes its own elapsed time.

## Resampling sensitivity

The South China Sea ledger uses 200,000 bootstrap draws. For the three comparisons in the [sensitivity record](../revision3/reference/monte_carlo_sensitivity.csv), the main analysis samples multinomial block counts with NumPy's default generator seeded by 20261203 + 100 times block length in days + number of calendar blocks. A second calculation draws block indices with replacement in batches of 1,000, with PCG64 seeded by 20251219 + 1000 times block length in days + number of calendar blocks.

Three Holm-adjusted p-values cross 0.05 under this change. At 540 h and a 14-day block length the proposed-versus-direct DLinear comparison changes from 0.04661 to 0.05015. The count in Table 7(d) is 4/10 under the prespecified calculation and 3/10 under the alternative. The GRU residual-versus-direct comparison belongs to a separate family. The 3 h BiLSTM change in the seasonal reference already fails the three-block-length rule in Table 7(g). These comparisons are separate from the US West Coast 540 h buoy result.

## Checkpoint replay and numerical precision

The paper evaluates the 1, 3 and 6 h forecasts. The replay command checks the selected weights on a fixed set of inputs. The full-window tables use signed error sums and counts by issue.

| Record | Check and reference |
|---|---|
| R1 | 12 five-year fits. CPU first-issue checks use prepared predictions and MAEs. The per-lead CSV also gives errors against the archived evaluation totals. |
| R2 | Earlier nine-model comparison, including a different batch layout. The same weights are checked again in R3 against the matched device reference. |
| R3 | All 21 matched fits, including the nine R2 files. Both CPU and CUDA reference outputs are supplied. |
| R4 | 32 required checkpoint checks for 21 final runs and their relevant 16,000-step states. Shared states are reused. |

The default checkpoint command checks weights, coverage and the three study leads for R1, R3 and R4. The [replay records](../acceptance/revision3_devices.json) give the results for each group. The [training and evaluation examples](../acceptance/revision3_fit_probes.json) record checkpoint selection, reloading and forecast evaluation.

### R1 forecast check

The [R1 comparison](../revision3/r1_transfer.py) runs CUDA inference with TF32 disabled and decodes angles in double precision. At each study lead, the absolute circular difference must be at most 0.0001 degrees at each of 563 cells. The circular MAEs must agree to within 0.00001 degrees for each of the 12 models.

## Base evidence and earlier verification records


| Evidence | Replay level |
|---|---|
| South China Sea and U.S. West Coast ERA5 | Build from original files and compare array SHA-256. Both rebuilt axes match their study references. |
| South China Sea and West Coast validation tables, confidence intervals and Holm decisions | Recompute using paired reference predictions or archived per-issue error sums, paired masks and sample counts. |
| Datawell table | Recompute the results for 14 matched hours from the included instrument extracts and frozen paired forecasts. See the [Datawell README](../data/datawell/README.md) for the standalone command. |
| West Coast model | Recompute 210 fixed predictions, 42 additional station-time-lead predictions and a 24-issue ERA5 grid probe from the rebuilt axis. |
| Historical ECMWF | Decode and verify all 1,770 GRIB2 messages and 8,850 nearest-gridpoint values using the separate ecCodes 2.50.0 environment. A total of 7,747 evaluations enter the common comparison. |
| Figure sources | Regenerate nine numerical figures and provide the six archived maps or diagrams. |
| Deep-learning checkpoints | All 159 originals match their accepted checksums, load strictly and replay fixed held-out forecasts from the original input pipeline. The portable example repeats the first-issue check using prepared feature arrays. |

The standalone command puts logs in `output/logs/`, per-family statistical ledgers in `output/statistics/`, the table checks and manuscript-layout CSVs in `output/tables/`, figures in `output/figures/` and the run report at `output/reproduction_report.json`.

`acceptance/v2_1_0_paper_replay.json` records the v2.1.0 check of 1,630 numerical positions in 18 tables. `acceptance/release_replay.json` also records the 2,051 resampling rows and the raw-source checks. `acceptance/release_raw_replay.json` records the one-command run from source archives. `acceptance/resource_measurement.json` records the command's sampled memory usage and runtime in the reference environment.

The original statistical ledger used a combined Holm family for 77 short-window comparisons. The paper describes 70 short deep-learning comparisons and seven separate short climatology comparisons. The replay reports the archived values and also calculates the two families separately in `short_declared_separate_holm.csv`. The Holm significance decisions at 0.05 agree for all block lengths. Numerical adjusted p-values can differ.

Reference outputs are for verification. Do not use test outcomes to select settings for new training.

The statistical ledgers store signed error sums and counts by issue. The replay recalculates differences, confidence intervals and multiplicity adjustments from these totals. Where a ledger contains only differences, the absolute model and comparator MAEs come from its archived summary. For Table 9(b), the replay recalculates both MAEs and the paired intervals from the released sample-level predictions. Figure 10(b) uses the three fixed noise realisations at each amplitude, averaged from the released error totals.
