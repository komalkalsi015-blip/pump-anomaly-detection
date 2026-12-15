# Data

## `original/`: SKAB (Skoltech Anomaly Benchmark) v0.9, unchanged

- **Source:** https://github.com/waico/SKAB (direct data folder: https://github.com/waico/SKAB/tree/master/data)
- **Mirror:** https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab
- **Licence:** GPL-3.0 (https://www.gnu.org/licenses/gpl-3.0.html). These files are an unchanged copy, redistributed under that licence with credit to the SKAB authors (Katser & Kozitsin, Skoltech).

| Folder | Files | Content |
| --- | --- | --- |
| `anomaly-free/` | 1 | 9,405 s (2.6 h) of normal operation, no labels |
| `valve1/` | 16 | Valve at the pump inlet closed partway through the run |
| `valve2/` | 4 | Valve at the pump outlet closed partway through the run |
| `other/` | 14 | Leaks, rotor imbalance, cavitation, hot water, water level changes |

Every file is semicolon separated: `datetime; Accelerometer1RMS; Accelerometer2RMS; Current; Pressure; Temperature; Thermocouple; Voltage; Volume Flow RateRMS; anomaly; changepoint`. See `original/SKAB_STRUCTURE.md` for what each `other/` file simulates. To download a fresh copy: `python -m src.download_data`.

## `processed/`: calibrated runs

Written by `python -m src.preprocess` (also run by `python -m src.train`).

- `<group>_<n>_calibrated.csv`: one file per fault run. The 8 sensors are centred on the run's first 400 s and divided by their standard deviation there, so 0 = normal start-up level. It also contains the `anomaly` and `changepoint` labels and a `part` column (`calibration` = first 400 s, `evaluation` = the rest).
- `anomaly-free_calibrated.csv`: the normal recording, calibrated on the whole recording.
- `runs_summary.csv`: each run's role (validation or test), length, share of anomalous seconds and first fault second.

Run `other/2` is not processed: its fault starts at 104 s, inside the calibration window (see `config.yaml`, `excluded_runs`).
