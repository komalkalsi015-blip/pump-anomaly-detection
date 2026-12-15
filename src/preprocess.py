"""Write the processed (calibrated) data to data/processed/.

    python -m src.preprocess

For every fault run this saves one CSV with the calibrated sensor values
(0 = the run's normal start-up level, 1 = one normal standard deviation),
the labels, and whether the row belongs to the calibration window or the
evaluation part. It also saves the calibrated anomaly-free recording and a
summary table. The training script calls this too, so the processed files
always match the models.
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.data import load_all, split_runs


def main() -> None:
    free_scaled, runs = load_all()
    val, _ = split_runs(runs)
    val_names = {r.name for r in val}
    out = config.PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    free_scaled.to_csv(out / "anomaly-free_calibrated.csv", float_format="%.5f")
    rows = []
    for r in runs:
        df = r.scaled.copy()
        df["anomaly"] = r.raw["anomaly"].to_numpy()
        df["changepoint"] = r.raw["changepoint"].to_numpy()
        df["part"] = ["evaluation" if t else "calibration" for t in r.is_test]
        df.to_csv(out / f"{r.name.replace('/', '_')}_calibrated.csv", float_format="%.5f")
        rows.append({
            "run": r.name,
            "role": "validation" if r.name in val_names else "test",
            "rows": len(df),
            "anomaly_share": round(float(r.labels.mean()), 3),
            "first_fault_s": int(r.labels.argmax()),
        })
    pd.DataFrame(rows).to_csv(out / "runs_summary.csv", index=False)
    print(f"Saved {len(runs) + 1} calibrated files and runs_summary.csv to {out}")


if __name__ == "__main__":
    main()
