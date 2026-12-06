# Datawell observations for Table 11(f)

The public record contains the observation values used for the 14 target hours in the South China Sea in situ comparison (nine on 25 January, four on 3 April and one on 5 April 2026). The three files under `raw/` are direct column and time extracts from the instrument and receiver records. This is the paper's observation subset, not the complete instrument archive. The original records are retained by the authors.

| File | Content |
|---|---|
| `raw/observed_wave_summaries.csv` | Observed peak direction, wave height, period and spread, the recording and measurement times, and the validation key. January values are from the Waves5 summary export; April values are from the matched DWR-MkIII receiver summaries. Wave height is in metres. |
| `raw/directional_spectra.csv` | Observed spectral density and direction per frequency band, extracted from the Waves5 F20/F21 records (100 bands per January record) and the April receiver spectra (64 bands per record). The April second directional moments are included as reported. The band widths follow the study's integration rule. |
| `raw/april_displacement.csv` | Timestamped heave, north and west wave displacement for the five retained April observation blocks. Displacements are in metres and describe wave-induced instrument motion, not the geographic positions of the buoy. |
| `halfhour_qc.csv` | The 40 candidate records in the published windows, their quality decisions and flags. Location-related flags preserve the frozen decisions. |
| `hourly_observations.csv` | The 14 published hour-level matches, the model grid identifiers and the observed directions paired in the study. |

The source clock convention is end-stamped for the January Waves5 records. For April, the receiver stamp follows the start of the matched measurement block by one hour; the archived displacement timestamps show the measurement window directly. The paired table reports the exact target hours used in the manuscript. The archive excludes GPS trajectories and fixes, device or receiver logs, device identifiers and 1 April records. The geographic screening decisions can be inspected from the released QC flags; a fresh GPS-based screening would require the original tracks.

The mean and peak directions retain the original instrument north reference. The [paired predictions](../../evidence/datawell/hourly_pairs.csv) and [comparison script](../../code/field_observations/reproduce_table11f.py) are included in this repository. To reproduce both rows of Table 11(f), run the following command from the repository root:

```sh
python -X utf8 code/field_observations/reproduce_table11f.py
```
