# South China Sea ERA5 paired-error summaries for Table 7(c)

This archive contains derived hourly sums of circular absolute errors and counts of the common valid grid cells. The reference for these comparisons is ERA5 reanalysis. There are no ERA5 source fields, buoy observations, ECMWF forecast snapshots, model weights, or private metadata in this archive.

- The issue time is UTC. The verification time is issue time plus the lead time shown in the filename. `lead_4320h.csv` represents 180 days.
- Each error-sum column contains the sum, in degrees, across the same valid grid cells for that issue time and lead. A full-window MAE is the sum of one column divided by the sum of `n_valid`. The paired difference is proposed MAE minus the comparator MAE. The AR(24) baseline uses the issue-time direction and the preceding 23 hours.
- The two `table7c_*_statistics.csv` files give the reported intervals and p-values for 7-, 14- and 28-day blocks. The paired block bootstrap draws contiguous, non-overlapping calendar blocks with replacement at each length (200,000 draws); the same sampled blocks carry both methods. Each draw divides the accumulated error difference by the accumulated valid count. For each duration the seven leads times the two comparators form a 14-test Holm family, separately for short and long leads. These are test-period summaries; they do not contain data for fitting or selecting a new predictor.
- This archive can be provided or deposited separately. The complete training code and third-party source records are outside its scope.
