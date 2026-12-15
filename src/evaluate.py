"""Turning scores into alarms, and measuring how good the alarms are."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src import config
from src.data import Run


def smooth(scores: np.ndarray, window: int = config.SCORE_SMOOTHING) -> np.ndarray:
    """Backward-looking rolling median, so it can run live."""
    return pd.Series(scores).rolling(window, min_periods=1).median().to_numpy()


def run_scores(detector, run: Run) -> np.ndarray:
    return smooth(detector.score(run.scaled))


def collect(detector, runs: list[Run]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Labels, smoothed scores and run names for the test part of every run."""
    ys, ss, names = [], [], []
    for r in runs:
        s = run_scores(detector, r)
        ys.append(r.labels[r.is_test])
        ss.append(s[r.is_test])
        names += [r.name] * int(r.is_test.sum())
    return np.concatenate(ys), np.concatenate(ss), names


def choose_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Pick the alarm level that gives the best F1 on the validation runs.
    Candidates are the 1st..99th percentiles of the validation scores."""
    candidates = np.unique(np.percentile(scores, np.linspace(1, 99, 99)))
    f1s = [f1_score(y, (scores > t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "F1": f1_score(y, pred, zero_division=0),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "FAR %": 100 * fp / max(fp + tn, 1),   # false alarm rate
        "MAR %": 100 * fn / max(fn + tp, 1),   # missed alarm rate
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def per_group(y: np.ndarray, pred: np.ndarray, names: list[str]) -> pd.DataFrame:
    """F1 per fault family (valve1, valve2, other)."""
    df = pd.DataFrame({"y": y, "pred": pred, "group": [n.split("/")[0] for n in names]})
    rows = {g: metrics(d["y"].to_numpy(), d["pred"].to_numpy()) for g, d in df.groupby("group")}
    return pd.DataFrame(rows).T[["F1", "Precision", "Recall", "FAR %", "MAR %"]]
