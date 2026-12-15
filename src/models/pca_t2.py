"""Statistical model: PCA with Hotelling's T² and the Q (SPE) statistic.

PCA learns the main directions in which normal sensor readings vary together.
- T² measures how far a point is from the centre inside that normal space.
- Q measures how much of the point PCA cannot explain (the residual), which
  catches broken correlations, for example pressure dropping while current
  stays the same.
Both are divided by their 99th percentile on training data and added, so the
two parts are on the same scale.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_features, sensor_of


class PCADetector:
    name = "PCA (T² + Q)"
    file_name = "pca_t2.joblib"

    def __init__(self, explained_variance: float = config.PCA_EXPLAINED_VARIANCE):
        self.explained_variance = explained_variance
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=explained_variance, random_state=config.RANDOM_STATE)
        self.columns: list[str] | None = None
        self.t2_ref = 1.0
        self.q_ref = 1.0

    def _parts(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs = self.scaler.transform(X)
        T = self.pca.transform(Xs)
        t2 = np.sum(T**2 / self.pca.explained_variance_, axis=1)
        resid = Xs - self.pca.inverse_transform(T)
        q = np.sum(resid**2, axis=1)
        return t2, q, resid

    def fit(self, train_frames: list[pd.DataFrame]) -> "PCADetector":
        X = pd.concat([make_features(f) for f in train_frames])
        self.columns = list(X.columns)
        Xs = self.scaler.fit_transform(X.to_numpy())
        self.pca.fit(Xs)
        t2, q, _ = self._parts(X.to_numpy())
        self.t2_ref = np.percentile(t2, 99)
        self.q_ref = np.percentile(q, 99)
        return self

    def score(self, scaled: pd.DataFrame) -> np.ndarray:
        X = make_features(scaled)[self.columns].to_numpy()
        t2, q, _ = self._parts(X)
        return t2 / self.t2_ref + q / self.q_ref

    def contributions(self, scaled: pd.DataFrame) -> pd.DataFrame:
        # Each sensor's share of the Q residual (summed over its features).
        X = make_features(scaled)[self.columns].to_numpy()
        _, _, resid = self._parts(X)
        r = pd.DataFrame(resid**2, columns=self.columns, index=scaled.index)
        r = r.T.groupby(sensor_of).sum().T[config.SENSORS]
        return r.div(r.sum(axis=1) + 1e-9, axis=0)

    def save(self, path):
        joblib.dump(self.__dict__, path)

    @classmethod
    def load(cls, path) -> "PCADetector":
        obj = cls()
        obj.__dict__.update(joblib.load(path))
        return obj
