"""Loads config.yaml (project root) and exposes its values as constants.

Edit config.yaml to change settings; the rest of the code imports them from here.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config.yaml"

with open(CONFIG_FILE, encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

# Paths
DATA_DIR = ROOT / CFG["paths"]["original_data"]
PROCESSED_DIR = ROOT / CFG["paths"]["processed_data"]
MODEL_DIR = ROOT / CFG["paths"]["models"]
RESULTS_DIR = ROOT / CFG["paths"]["results"]
FIGURE_DIR = ROOT / CFG["paths"]["figures"]

# Dataset
SOURCE_URL = CFG["dataset"]["source_url"]
RAW_BASE_URL = CFG["dataset"]["raw_base_url"]
SENSOR_LABELS = dict(CFG["dataset"]["sensors"])
SENSORS = list(SENSOR_LABELS)
FAULT_GROUPS = CFG["dataset"]["fault_groups"]
EXCLUDED_RUNS = CFG["dataset"]["excluded_runs"]

# Preprocessing
CALIBRATION_ROWS = CFG["preprocessing"]["calibration_rows"]
SCALE_FLOOR_FRACTION = CFG["preprocessing"]["scale_floor_fraction"]
ROLL_WINDOWS = CFG["preprocessing"]["roll_windows"]

# Decision layer
SCORE_SMOOTHING = CFG["decision"]["score_smoothing"]
VALIDATION_EVERY = CFG["decision"]["validation_every"]

# Models
IF_N_ESTIMATORS = CFG["isolation_forest"]["n_estimators"]
PCA_EXPLAINED_VARIANCE = CFG["pca"]["explained_variance"]
SEQ_LEN = CFG["lstm_autoencoder"]["seq_len"]
LSTM_HIDDEN = CFG["lstm_autoencoder"]["hidden"]
LSTM_LATENT = CFG["lstm_autoencoder"]["latent"]
LSTM_EPOCHS = CFG["lstm_autoencoder"]["epochs"]
LSTM_BATCH = CFG["lstm_autoencoder"]["batch_size"]
LSTM_LR = CFG["lstm_autoencoder"]["learning_rate"]

RANDOM_STATE = CFG["random_state"]
