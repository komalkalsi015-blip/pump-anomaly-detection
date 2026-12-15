"""Quick checks that the data loads and every model produces sensible scores.

Run from the project root:  python -m pytest -q
"""
import numpy as np
import pytest

from src import config
from src.data import load_all, split_runs, training_frames
from src.evaluate import choose_threshold, metrics, smooth
from src.features import make_features
from src.models import DETECTORS


@pytest.fixture(scope="module")
def data():
    free, runs = load_all()
    return free, runs


def test_all_files_load(data):
    free, runs = data
    assert len(runs) == 34 - len(config.EXCLUDED_RUNS)
    assert list(free.columns) == config.SENSORS
    for r in runs:
        assert not r.scaled.isna().any().any(), r.name
        assert set(np.unique(r.labels)) <= {0, 1}


def test_calibration_window_is_normal(data):
    # The SKAB convention we rely on: no faults in the first 400 rows.
    _, runs = data
    for r in runs:
        assert r.labels[: config.CALIBRATION_ROWS].sum() == 0, r.name


def test_split_has_no_overlap(data):
    _, runs = data
    val, test = split_runs(runs)
    assert not {r.name for r in val} & {r.name for r in test}
    assert len(val) + len(test) == len(runs)


def test_features_are_causal(data):
    # Changing the future must not change today's features.
    _, runs = data
    scaled = runs[0].scaled.copy()
    before = make_features(scaled).iloc[500].copy()
    scaled.iloc[501:] = 99.0
    after = make_features(scaled).iloc[500]
    assert np.allclose(before.to_numpy(), after.to_numpy())


@pytest.mark.parametrize("key", ["isolation_forest", "pca_t2"])
def test_detector_scores(data, key):
    free, runs = data
    det = DETECTORS[key]().fit(training_frames(free, runs[:3]))
    s = det.score(runs[0].scaled)
    assert s.shape == (len(runs[0].raw),)
    assert np.isfinite(s).all()
    c = det.contributions(runs[0].scaled)
    assert np.allclose(c.sum(axis=1), 1.0, atol=1e-6)


def test_threshold_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.15, 0.9, 0.8, 0.95])
    thr = choose_threshold(y, s)
    m = metrics(y, (s > thr).astype(int))
    assert m["F1"] == 1.0
    assert smooth(np.array([0, 10, 0, 0]), window=3)[2] == 0


def test_config_yaml_is_used():
    # Settings come from config.yaml, and every path it names exists.
    assert config.CONFIG_FILE.name == "config.yaml"
    assert len(config.SENSORS) == 8
    assert config.DATA_DIR.exists() and (config.DATA_DIR / "anomaly-free").exists()
    assert config.MODEL_DIR.exists()
