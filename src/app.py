"""Pump Monitor: a Streamlit demo that replays a SKAB experiment as if the
sensor readings were arriving live, and raises alarms with the trained models.

Run from the project root:
    streamlit run src/app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

from src import config  # noqa: E402
from src.data import load_anomaly_free, load_csv, list_experiments, prepare_run, scale_floor  # noqa: E402
from src.evaluate import metrics, smooth  # noqa: E402
from src.models import DETECTORS  # noqa: E402

st.set_page_config(page_title="Pump Monitor: IoT anomaly detection", layout="wide")


SENSOR_COLORS = ["#1f77b4", "#9467bd", "#2ca02c", "#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


@st.cache_resource
def load_models():
    thr_file = config.MODEL_DIR / "thresholds.json"
    if not thr_file.exists():
        return None, None
    thresholds = json.loads(thr_file.read_text())
    models = {key: cls.load(config.MODEL_DIR / cls.file_name) for key, cls in DETECTORS.items()}
    return models, thresholds


@st.cache_data
def load_run(name: str):
    floor = scale_floor(load_anomaly_free())
    return prepare_run(name, load_csv(list_experiments()[name]), floor)


@st.cache_data
def analyse(name: str, model_key: str):
    models, _ = load_models()
    run = load_run(name)
    det = models[model_key]
    score = smooth(det.score(run.scaled))
    contrib = det.contributions(run.scaled).rolling(config.SCORE_SMOOTHING, min_periods=1).mean()
    return score, contrib


def monitor_figure(run, score, threshold, upto: int, sensors: list[str]):
    t = np.arange(upto)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.06,
                        subplot_titles=("Sensor readings (calibrated, 5 s average, 0 = normal)", "Anomaly score"))
    smoothed = run.scaled.rolling(5, min_periods=1).mean()  # 5 s mean, easier to read
    for s in sensors:
        fig.add_trace(go.Scatter(x=t, y=smoothed[s].iloc[:upto], name=config.SENSOR_LABELS[s], mode="lines",
                                 line=dict(width=1.2, color=SENSOR_COLORS[config.SENSORS.index(s)])), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=score[:upto], name="Score", mode="lines",
                             line=dict(color="black", width=1.5)), row=2, col=1)
    fig.add_hline(y=threshold, line=dict(color="red", dash="dash"), row=2, col=1,
                  annotation_text="alarm threshold", annotation_position="top left")
    # Shade alarms in red
    alarm = score[:upto] > threshold
    alarm[: config.CALIBRATION_ROWS] = False  # no alarms while calibrating
    for start, end in _segments(alarm):
        fig.add_vrect(x0=start, x1=end, fillcolor="red", opacity=0.15, line_width=0)
    fig.add_vline(x=config.CALIBRATION_ROWS, line=dict(color="green", width=1))
    fig.update_xaxes(range=[0, len(run.raw)], title_text="Seconds since start", row=2, col=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
    return fig


def _segments(mask: np.ndarray):
    """Start/end index of each run of True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def live_tab(models, thresholds):
    names = list(list_experiments().keys())
    split = json.loads((config.RESULTS_DIR / "split.json").read_text()) if (config.RESULTS_DIR / "split.json").exists() else {}
    with st.sidebar:
        st.header("Controls")
        name = st.selectbox("Experiment", names, index=names.index("valve1/1") if "valve1/1" in names else 0,
                            help="Test runs were never used for training or for choosing the threshold.")
        if split:
            st.caption("Role in evaluation: **" + ("test" if name in split.get("test", []) else "validation") + "** run")
        model_key = st.radio("Model", list(DETECTORS.keys()), format_func=lambda k: DETECTORS[k].name, index=1)
        speed = st.slider("Replay speed (seconds of data per frame)", 5, 60, 20)
        sensors = st.multiselect("Sensors to show", config.SENSORS, default=["Accelerometer1RMS", "Current", "Pressure", "Volume Flow RateRMS"],
                                 format_func=lambda s: config.SENSOR_LABELS[s])
        show_truth = st.checkbox("Show true fault labels after the replay", value=True)

    run = load_run(name)
    score, contrib = analyse(name, model_key)
    thr = thresholds[model_key]

    col_a, col_b, col_c = st.columns(3)
    status = col_a.empty()
    clock = col_b.empty()
    culprit = col_c.empty()
    chart = st.empty()

    def draw(upto: int):
        now = upto - 1
        is_alarm = score[now] > thr and now >= config.CALIBRATION_ROWS
        if now < config.CALIBRATION_ROWS:
            status.info("Calibrating on normal start-up data ...")
        elif is_alarm:
            status.error("ALARM: abnormal pump behaviour")
        else:
            status.success("Normal operation")
        clock.metric("Time", f"{now // 60:02d}:{now % 60:02d}", help="minutes:seconds since the run started")
        top = contrib.iloc[now].sort_values(ascending=False)
        culprit.metric("Main contributing sensor", config.SENSOR_LABELS[top.index[0]], f"{top.iloc[0]:.0%} of score",
                       delta_color="off")
        chart.plotly_chart(monitor_figure(run, score, thr, upto, sensors or config.SENSORS), width="stretch")

    if st.button("▶ Start live replay", type="primary"):
        for upto in range(speed, len(run.raw) + 1, speed):
            draw(upto)
            time.sleep(0.15)
    draw(len(run.raw))

    test = run.is_test
    pred = (score[test] > thr).astype(int)
    m = metrics(run.labels[test], pred)
    st.subheader("How did the model do on this run?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("F1", f"{m['F1']:.2f}")
    c2.metric("Faulty seconds caught", f"{m['TP']} / {m['TP'] + m['FN']}")
    c3.metric("False alarm seconds", f"{m['FP']}")
    first_alarm = np.argmax(pred) if pred.any() else None
    fault_start = np.argmax(run.labels[test]) if run.labels[test].any() else None
    if first_alarm is not None and fault_start is not None:
        c4.metric("Detection delay", f"{first_alarm - fault_start:+d} s", help="Negative = alarm came before the labelled fault")
    if show_truth:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=run.labels, name="True fault", fill="tozeroy", line=dict(color="grey")))
        alarms = (score > thr).astype(int) * 0.8
        alarms[: config.CALIBRATION_ROWS] = 0
        fig.add_trace(go.Scatter(y=alarms, name="Alarm", line=dict(color="red")))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(showticklabels=False))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Why the alarm? Sensor contributions over the fault window")
    window = contrib[run.labels == 1] if run.labels.any() else contrib
    share = window.mean().rename(index=config.SENSOR_LABELS).sort_values()
    st.bar_chart(share, horizontal=True)


def results_tab():
    st.subheader("Model comparison on the held-out test runs")
    mfile = config.RESULTS_DIR / "metrics.csv"
    if not mfile.exists():
        st.warning("Run `python -m src.train` first.")
        return
    table = pd.read_csv(mfile, index_col=0)
    st.dataframe(table[["F1", "Precision", "Recall", "FAR %", "MAR %"]].style.format("{:.3f}")
                 .highlight_max(subset=["F1"], props="background-color:#cde9d6; color:black; font-weight:bold""), width="stretch")
    st.caption("FAR = false alarm rate, MAR = missed alarm rate. 'Always alarm' is a trivial baseline every model must beat.")
    for fig in ["model_comparison.png", "f1_per_group.png", "example_run.png"]:
        path = config.FIGURE_DIR / fig
        if path.exists():
            st.image(str(path), width=900)


def about_tab():
    st.markdown(
        """
**Problem.** Unplanned pump failures stop production. Fixed sensor limits miss slow faults
and raise too many false alarms. This app learns what *normal* looks like from 8 sensors and
flags behaviour that does not fit.

**Data.** [SKAB, the Skoltech Anomaly Benchmark](https://github.com/waico/SKAB) (GPL-3.0):
34 experiments on a water-pump testbed, one reading per second, with labelled faults
(closed valves, leaks, rotor imbalance, cavitation, hot water).

**Pipeline.** Calibrate each run on its first 400 s → rolling features → detector →
smoothed score → threshold (chosen on validation runs) → alarm + sensor explanation.

**Models.** Isolation Forest (baseline), PCA with Hotelling's T² and Q statistic,
LSTM autoencoder (PyTorch).
"""
    )


def main():
    st.title("🛠️ Pump Monitor: real-time anomaly detection for industrial IoT")
    models, thresholds = load_models()
    if models is None:
        st.error("No trained models found. Run `python -m src.train` from the project root, then reload.")
        st.stop()
    live, results, about = st.tabs(["Live monitor", "Model results", "About"])
    with live:
        live_tab(models, thresholds)
    with results:
        results_tab()
    with about:
        about_tab()


main()
