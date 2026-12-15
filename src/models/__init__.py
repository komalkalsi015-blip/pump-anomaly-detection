"""Anomaly detectors. Every detector has the same interface, so the training
script and the app can treat them the same way:

    fit(train_frames)          learn normal behaviour from calibrated DataFrames
    score(scaled) -> ndarray   one anomaly score per row (higher = stranger)
    contributions(scaled)      each sensor's share of the score, rows x sensors
    save(path) / load(path)
"""
from src.models.isolation_forest import IsolationForestDetector
from src.models.lstm_ae import LSTMAutoencoderDetector
from src.models.pca_t2 import PCADetector

DETECTORS = {
    "isolation_forest": IsolationForestDetector,
    "pca_t2": PCADetector,
    "lstm_ae": LSTMAutoencoderDetector,
}

__all__ = ["DETECTORS", "IsolationForestDetector", "PCADetector", "LSTMAutoencoderDetector"]
