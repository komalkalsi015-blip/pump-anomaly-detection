"""Baseline: Isolation Forest on the rolling features.

Isolation Forest isolates points with random splits. Unusual points need
fewer splits, so they get a higher score. It is fast and needs no labels,
which makes it a common first baseline for industrial anomaly detection.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config
from src.features import make_features, sensor_of


class IsolationForestDetector:
    name = "Isolation Forest"
    file_name = "isolation_forest.joblib"

    def __init__(self, n_estimators: int = config.IF_N_ESTIMATORS):
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination="auto", random_state=config.RANDOM_STATE, n_jobs=-1
        )
        self.columns: list[str] | None = None

    def fit(self, train_frames: list[pd.DataFrame]) -> "IsolationForestDetector":
        X = pd.concat([make_features(f) for f in train_frames])
        self.columns = list(X.columns)
        self.model.fit(X.to_numpy())
        return self

    def score(self, scaled: pd.DataFrame) -> np.ndarray:
        X = make_features(scaled)[self.columns].to_numpy()
        return -self.model.score_samples(X)  # flip sign: higher = more anomalous

    def contributions(self, scaled: pd.DataFrame) -> pd.DataFrame:
        # Isolation Forest has no built-in per-feature attribution, so we use
        # how far each sensor's 5 s mean sits from its calibrated normal (|z|).
        z = make_features(scaled)[[f"{s}__mean5" for s in config.SENSORS]].abs()
        z.columns = [sensor_of(c) for c in z.columns]
        return z.div(z.sum(axis=1) + 1e-9, axis=0)

    def save(self, path):
        joblib.dump({"model": self.model, "columns": self.columns}, path)

    @classmethod
    def load(cls, path) -> "IsolationForestDetector":
        obj = cls()
        d = joblib.load(path)
        obj.model, obj.columns = d["model"], d["columns"]
        return obj
