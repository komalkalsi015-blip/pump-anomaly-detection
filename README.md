# Pump Monitor: real-time anomaly detection for industrial IoT

M516 Business Project in Big Data & AI, Gisma University of Applied Sciences.

| | |
| --- | --- |
| **Author** | Komal Kalsi (Student ID: GH1042709) |
| **Demo video** | https://youtu.be/Y41Nj7427wc |
| **Repository** | https://github.com/komalkalsi015-blip/pump-anomaly-detection |
| **Dataset** | SKAB, https://github.com/waico/SKAB (GPL-3.0) |

A monitoring system for an industrial water pump. It learns what normal operation looks like from 8 sensors (vibration, current, pressure, temperatures, voltage, flow), raises an alarm when the readings stop fitting that pattern, and names the sensor that caused the alarm. Three detectors are compared: Isolation Forest, PCA with Hotelling's T² and Q statistics, and an LSTM autoencoder. A Streamlit app replays experiments second by second as if the data were arriving live.

![Live monitor](models/figures/app_live_monitor.png)

## Quick start

Python 3.10 or newer. No GPU needed; everything runs on a laptop CPU in under a minute.

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) rebuild processed data, retrain all models, regenerate results (~30 s)
python -m src.train

# 3. Run the demo app
streamlit run src/app.py             # opens http://localhost:8501

# 4. Run the tests
python -m pytest -q
```

The data and the trained models are already in the repository, so step 3 works straight after step 1. If `data/original/` is empty, run `python -m src.download_data` first. All settings (paths, sensors, window sizes, model hyperparameters) are in `config.yaml`.

## Results

Test results on 22 held-out experiments (no test run was used for training or for choosing thresholds). Point-wise metrics on every second after the calibration window.

| Model | F1 | Precision | Recall | False alarm rate | Missed alarm rate |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.784 | 0.721 | 0.859 | 39.9 % | 14.1 % |
| **PCA (T² + Q)** | **0.789** | **0.762** | 0.818 | **30.7 %** | 18.2 % |
| LSTM Autoencoder | 0.745 | 0.660 | 0.855 | 52.9 % | 14.5 % |
| Always alarm (baseline) | 0.706 | 0.546 | 1.000 | 100 % | 0 % |

PCA (T² + Q) is the recommended model: best F1, fewest false alarms, trains in under a second and its alarms can be traced back to individual sensors. For context, the published SKAB leaderboard reports F1 0.29 to 0.78 for its outlier detection task, under a different protocol (one model per experiment), so the numbers are indicative, not directly comparable.

![Model comparison](models/figures/model_comparison.png)

## How it works

![Flow diagram](models/figures/flow_diagram.png)

1. **Load and check** (`src/data.py`): reads the 34 fault experiments and the 2.6 h anomaly-free recording. A data-quality test found that in `other/2` the fault starts after 104 s, inside the calibration window, so that run is excluded.
2. **Calibrate** (`src/data.py`, `src/preprocess.py`): every run starts at a slightly different operating point, so each run is centred and scaled on its own first 400 s of normal operation, the way a real monitor would calibrate after start-up. The calibrated runs are saved to `data/processed/`.
3. **Features** (`src/features.py`): backward-looking 5 s and 30 s rolling mean and standard deviation per sensor. Nothing uses future data.
4. **Detectors** (`src/models/`): trained only on normal data (no labels). Each returns one anomaly score per second and each sensor's share of that score.
5. **Decision** (`src/evaluate.py`): scores are smoothed with a 10 s rolling median. The alarm threshold is the one with the best F1 on 11 validation experiments.
6. **Evaluate** (`src/train.py`): F1, precision, recall, false alarm rate and missed alarm rate on 22 test experiments, overall and per fault family.

## Repository structure

| Path | What it holds |
| --- | --- |
| `data/` | Original and processed data: `original/` is the unchanged SKAB dataset (GPL-3.0), `processed/` holds the calibrated runs and `runs_summary.csv` |
| `notebooks/` | Data exploration: `01_eda.ipynb` (EDA) and `02_model_comparison.ipynb` (threshold trade-off, detection delay) |
| `src/` | Main Python code (see below) |
| `models/` | Trained models (`*.joblib`, `lstm_ae.pt`, `thresholds.json`), their test results (`results/`) and figures (`figures/`) |
| `tests/` | Code and data testing: 8 checks on the config, data, calibration, split, causality, models and metrics |
| `README.md` | How to run the project |
| `requirements.txt` | Required library versions |
| `config.yaml` | Project settings |
| `.gitignore` | Files excluded from Git |

`src/` in detail:

| File | Purpose |
| --- | --- |
| `config.py` | reads `config.yaml` and exposes the settings |
| `download_data.py` | downloads SKAB into `data/original/` |
| `data.py` | loading, data-quality exclusion, calibration, validation/test split |
| `preprocess.py` | writes the calibrated runs to `data/processed/` |
| `features.py` | backward-looking rolling features |
| `models/` | `isolation_forest.py`, `pca_t2.py`, `lstm_ae.py` |
| `evaluate.py` | score smoothing, threshold choice, metrics |
| `train.py` | end-to-end pipeline: preprocess, train, tune, evaluate, save, plot |
| `app.py` | Streamlit Pump Monitor (live replay, results, about) |
| `flow_diagram.py` | draws `models/figures/flow_diagram.png` |

## Design decisions

- **Unsupervised training.** Real plants have plenty of normal data and very few labelled failures, so the detectors learn from normal data only. Labels are used only to choose the threshold (validation runs) and to measure performance (test runs).
- **Split by experiment, not by row.** Splitting rows at random would leak almost identical neighbouring seconds between training and test.
- **A trivial baseline is reported.** About 35 % of each run is labelled as faulty, so "always alarm" already reaches F1 0.71. Any model has to beat that to be useful.
- **Repeatable results.** Fixed random seeds; the LSTM trains on one CPU thread so `python -m src.train` gives the same numbers every time.

## Limitations

- False alarm rates are still high (31 % at best), mostly on the `other` fault family, where several faults change the sensors only slowly.
- The data come from one testbed. A real deployment would need recalibration per pump and retraining when equipment changes.
- The app replays recorded files. A production system would read sensors through MQTT or Kafka.

## Credits

Dataset: I. D. Katser and V. O. Kozitsin, *Skoltech Anomaly Benchmark (SKAB)*, Kaggle, 2020, doi:10.34740/KAGGLE/DSV/1693952. Libraries: scikit-learn, PyTorch, pandas, Streamlit, Plotly.
