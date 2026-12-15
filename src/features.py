"""Feature engineering: rolling statistics over the calibrated sensors.

All windows look only backwards in time, so a score at second t uses data up
to t and nothing from the future. That is what a live system can do.
"""
from __future__ import annotations

import pandas as pd

from src import config


def make_features(scaled: pd.DataFrame, windows: list[int] = config.ROLL_WINDOWS) -> pd.DataFrame:
    feats = [scaled.add_suffix("__value")]
    for w in windows:
        roll = scaled.rolling(w, min_periods=1)
        feats.append(roll.mean().add_suffix(f"__mean{w}"))
        feats.append(roll.std().fillna(0.0).add_suffix(f"__std{w}"))
    return pd.concat(feats, axis=1)


def sensor_of(feature_name: str) -> str:
    """'Pressure__mean30' -> 'Pressure'."""
    return feature_name.split("__")[0]
