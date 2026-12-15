"""Loading, calibrating and splitting the SKAB data."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_csv(path: Path) -> pd.DataFrame:
    """Read one SKAB file (semicolon separated) with a datetime index."""
    df = pd.read_csv(path, sep=";", parse_dates=["datetime"])
    df = df.sort_values("datetime").set_index("datetime")
    if "anomaly" not in df.columns:  # the anomaly-free file has no labels
        df["anomaly"] = 0.0
        df["changepoint"] = 0.0
    df[["anomaly", "changepoint"]] = df[["anomaly", "changepoint"]].astype(int)
    return df


def list_experiments(data_dir: Path = config.DATA_DIR) -> dict[str, Path]:
    """Return {"valve1/3": path, ...} for every fault experiment, sorted."""
    out = {}
    for group in config.FAULT_GROUPS:
        files = sorted((data_dir / group).glob("*.csv"), key=lambda p: int(p.stem))
        for f in files:
            name = f"{group}/{f.stem}"
            if name not in config.EXCLUDED_RUNS:
                out[name] = f
    if not out:
        raise FileNotFoundError(
            f"No SKAB files found in {data_dir}. Run `python -m src.download_data` first."
        )
    return out


def load_anomaly_free(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    return load_csv(data_dir / "anomaly-free" / "anomaly-free.csv")


@dataclass
class Calibration:
    """Per-run scaling learned from the first minutes of normal operation.

    Each SKAB run starts at a slightly different operating point (water
    temperature, pump speed), so a sensor value that is normal in one run can
    look abnormal in another. Like a real monitoring system that calibrates
    after start-up, we centre and scale every run on its own first
    CALIBRATION_ROWS rows. A minimum scale (floor) stops near-constant
    sensors from blowing up to huge z-scores.
    """

    center: pd.Series
    scale: pd.Series

    @classmethod
    def fit(cls, normal: pd.DataFrame, floor: pd.Series) -> "Calibration":
        center = normal[config.SENSORS].median()
        scale = normal[config.SENSORS].std().clip(lower=floor)
        return cls(center, scale)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df[config.SENSORS] - self.center) / self.scale


def scale_floor(anomaly_free: pd.DataFrame) -> pd.Series:
    """Smallest allowed scale per sensor: a fraction (config.yaml) of its spread in normal operation."""
    return anomaly_free[config.SENSORS].std() * config.SCALE_FLOOR_FRACTION


@dataclass
class Run:
    """One experiment, calibrated, with its labels."""

    name: str
    raw: pd.DataFrame          # original sensor values + labels
    scaled: pd.DataFrame       # calibrated sensor values
    is_test: np.ndarray        # True for rows after the calibration window

    @property
    def labels(self) -> np.ndarray:
        return self.raw["anomaly"].to_numpy()


def prepare_run(name: str, df: pd.DataFrame, floor: pd.Series,
                calib_rows: int = config.CALIBRATION_ROWS) -> Run:
    cal = Calibration.fit(df.iloc[:calib_rows], floor)
    is_test = np.arange(len(df)) >= calib_rows
    return Run(name=name, raw=df, scaled=cal.transform(df), is_test=is_test)


def load_all(data_dir: Path = config.DATA_DIR) -> tuple[pd.DataFrame, list[Run]]:
    """Load the anomaly-free recording and every fault run, calibrated.

    The anomaly-free recording is 2.6 hours long and drifts slowly (the water
    warms up), so it is calibrated on the whole recording. Its purpose is to
    show the models the full normal range, including that drift.
    """
    free_df = load_anomaly_free(data_dir)
    floor = scale_floor(free_df)
    free_scaled = Calibration.fit(free_df, floor).transform(free_df)
    runs = [prepare_run(n, load_csv(p), floor) for n, p in list_experiments(data_dir).items()]
    return free_scaled, runs


def split_runs(runs: list[Run]) -> tuple[list[Run], list[Run]]:
    """Every third experiment is used for validation (choosing the alarm
    threshold); the other two thirds are kept for the final test. The split
    is by whole experiment, so no test run is seen while tuning."""
    val = [r for i, r in enumerate(runs) if i % config.VALIDATION_EVERY == 0]
    test = [r for i, r in enumerate(runs) if i % config.VALIDATION_EVERY != 0]
    return val, test


def training_frames(free_scaled: pd.DataFrame, runs: list[Run]) -> list[pd.DataFrame]:
    """Normal data only: the anomaly-free recording plus the calibration
    window at the start of every run. No anomaly label is ever used here."""
    return [free_scaled] + [r.scaled.iloc[: config.CALIBRATION_ROWS] for r in runs]
