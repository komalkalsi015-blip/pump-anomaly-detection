"""Train all three detectors, pick thresholds, evaluate and save everything.

Run from the project root:
    python -m src.train
Outputs:
    models/*.joblib|pt        trained detectors
    models/thresholds.json    alarm threshold per detector
    data/processed/*.csv             calibrated runs (via src.preprocess)
    models/results/metrics.csv       test metrics per detector (+ a trivial baseline)
    models/results/per_group.csv     test F1 per fault family
    models/figures/*.png             figures used in the README and report
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import load_all, split_runs, training_frames
from src.evaluate import choose_threshold, collect, metrics, per_group, run_scores
from src.models import DETECTORS
from src.preprocess import main as preprocess


def main() -> None:
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading and calibrating data ...")
    preprocess()  # writes data/processed/
    free_scaled, runs = load_all()
    val_runs, test_runs = split_runs(runs)
    train = training_frames(free_scaled, runs)
    n_train = sum(len(f) for f in train)
    print(f"    {len(runs)} fault runs: {len(val_runs)} validation, {len(test_runs)} test; "
          f"{n_train:,} normal rows for training")

    results, groups, thresholds, detectors = {}, [], {}, {}
    for key, cls in DETECTORS.items():
        print(f"2/4 Training {cls.name} ...")
        t0 = time.time()
        det = cls().fit(train)
        print(f"    trained in {time.time() - t0:.1f}s")

        y_val, s_val, _ = collect(det, val_runs)
        thr = choose_threshold(y_val, s_val)
        y_test, s_test, names = collect(det, test_runs)
        pred = (s_test > thr).astype(int)

        results[cls.name] = metrics(y_test, pred)
        g = per_group(y_test, pred, names)
        g.insert(0, "Model", cls.name)
        groups.append(g)
        thresholds[key] = thr
        detectors[key] = det
        det.save(config.MODEL_DIR / cls.file_name)
        print(f"    threshold {thr:.4f}  ->  test F1 {results[cls.name]['F1']:.3f}")

    # A trivial "always alarm" detector: any useful model must beat this.
    y_test = np.concatenate([r.labels[r.is_test] for r in test_runs])
    results["Always alarm (baseline)"] = metrics(y_test, np.ones_like(y_test))

    print("3/4 Saving results ...")
    (config.MODEL_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results).T
    table.to_csv(config.RESULTS_DIR / "metrics.csv", float_format="%.3f")
    pd.concat(groups).to_csv(config.RESULTS_DIR / "per_group.csv", float_format="%.3f")
    split = {"validation": [r.name for r in val_runs], "test": [r.name for r in test_runs]}
    (config.RESULTS_DIR / "split.json").write_text(json.dumps(split, indent=2))

    print("4/4 Drawing figures ...")
    make_figures(table, pd.concat(groups), detectors, thresholds, test_runs)

    print("\nTest results (point-wise, test part of the test runs):")
    print(table[["F1", "Precision", "Recall", "FAR %", "MAR %"]].round(3).to_string())


def make_figures(table, groups, detectors, thresholds, test_runs) -> None:
    fig_dir = config.FIGURE_DIR
    models = [d.name for d in detectors.values()]

    # 1. Model comparison
    ax = table.loc[models + ["Always alarm (baseline)"], ["F1", "Precision", "Recall"]].plot.bar(
        figsize=(8, 4), rot=0, color=["#2a6f97", "#61a5c2", "#a9d6e5"])
    ax.set_ylim(0, 1.12)
    ax.legend(ncol=3, loc="upper center")
    ax.set_ylabel("Score (test runs)")
    ax.set_title("Model comparison on held-out test runs")
    plt.tight_layout()
    plt.savefig(fig_dir / "model_comparison.png", dpi=150)
    plt.close()

    # 2. F1 per fault family
    pivot = groups.reset_index().pivot(index="index", columns="Model", values="F1")[models]
    ax = pivot.plot.bar(figsize=(8, 4), rot=0, color=["#2a6f97", "#61a5c2", "#e07a5f"])
    ax.set_ylim(0, 1.12)
    ax.legend(ncol=3, loc="upper center", fontsize=8)
    ax.set_xlabel("Fault family")
    ax.set_ylabel("F1")
    ax.set_title("F1 by fault family")
    plt.tight_layout()
    plt.savefig(fig_dir / "f1_per_group.png", dpi=150)
    plt.close()

    # 3. Example run: sensors, score and alarms for each model
    run = test_runs[0]
    fig, axes = plt.subplots(1 + len(detectors), 1, figsize=(10, 2.2 * (1 + len(detectors))), sharex=True)
    t = np.arange(len(run.raw))
    axes[0].plot(t, run.scaled[config.SENSORS].to_numpy(), lw=0.8)
    axes[0].set_ylabel("Calibrated\nsensors")
    axes[0].set_title(f"Experiment {run.name}: grey = labelled anomaly, red = alarm")
    for ax, (key, det) in zip(axes[1:], detectors.items()):
        s = run_scores(det, run)
        ax.plot(t, s, color="black", lw=0.8)
        ax.axhline(thresholds[key], color="red", ls="--", lw=0.8)
        ax.set_ylabel(det.name.replace(" ", "\n", 1), fontsize=8)
        alarm = s > thresholds[key]
        ax.fill_between(t, 0, 1, where=alarm, color="red", alpha=0.25, transform=ax.get_xaxis_transform())
    for ax in axes:
        ax.fill_between(t, 0, 1, where=run.labels == 1, color="grey", alpha=0.2, transform=ax.get_xaxis_transform())
        ax.axvline(config.CALIBRATION_ROWS, color="green", lw=0.8)
    axes[-1].set_xlabel("Seconds (green line = end of calibration)")
    plt.tight_layout()
    plt.savefig(fig_dir / "example_run.png", dpi=150)
    plt.close()

    # 4. LSTM training loss
    lstm = detectors.get("lstm_ae")
    if lstm is not None and lstm.history:
        plt.figure(figsize=(5, 3))
        plt.plot(range(1, len(lstm.history) + 1), lstm.history, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss")
        plt.title("LSTM autoencoder training loss")
        plt.tight_layout()
        plt.savefig(fig_dir / "lstm_loss.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
