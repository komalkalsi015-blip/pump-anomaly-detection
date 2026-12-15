"""Draws the system flow diagram used in the report (models/figures/flow_diagram.png).

    python -m src.flow_diagram
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "models" / "figures" / "flow_diagram.png"

# (x, y, label, colour) – centres in axis units
BOXES = {
    "data": (1.2, 3.0, "SKAB CSV files\n35 runs, 8 sensors\n1 reading / s", "#dbe9f6"),
    "load": (3.6, 3.0, "Load + data-quality\ncheck\n(exclude other/2)", "#dbe9f6"),
    "calib": (6.0, 3.0, "Per-run calibration\non first 400 s\n(median / std)", "#dbe9f6"),
    "feat": (8.4, 3.0, "Rolling features\n5 s + 30 s\nmean and std", "#dbe9f6"),
    "if": (11.0, 4.3, "Isolation Forest", "#fde2c8"),
    "pca": (11.0, 3.0, "PCA  T² + Q", "#fde2c8"),
    "lstm": (11.0, 1.7, "LSTM autoencoder\n(30 s windows)", "#fde2c8"),
    "smooth": (13.6, 3.0, "Score smoothing\n10 s rolling median", "#e2f0d9"),
    "thr": (13.6, 0.4, "Alarm threshold\n(best F1 on\nvalidation runs)", "#e2f0d9"),
    "explain": (11.0, 0.4, "Alarm + main\ncontributing sensor", "#e2f0d9"),
    "app": (8.4, 1.0, "Streamlit\nPump Monitor", "#f4d6e4"),
    "eval": (8.4, -0.2, "Evaluation on\ntest runs\n(F1, FAR, MAR)", "#f4d6e4"),
}
EDGES = [
    ("data", "load"), ("load", "calib"), ("calib", "feat"),
    ("feat", "if"), ("feat", "pca"), ("calib", "lstm"),
    ("if", "smooth"), ("pca", "smooth"), ("lstm", "smooth"),
    ("smooth", "thr"), ("thr", "explain"), ("explain", "app"), ("explain", "eval"),
]
W, H = 2.0, 0.95


def edge_point(x, y, dx, dy):
    """Point where a line from the box centre (x, y) in direction (dx, dy) leaves the box."""
    pad = 0.08
    tx = (W / 2 + pad) / abs(dx) if dx else float("inf")
    ty = (H / 2 + pad) / abs(dy) if dy else float("inf")
    t = min(tx, ty)
    return x + dx * t, y + dy * t


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 6))
    for x, y, text, colour in BOXES.values():
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.05",
                                    fc=colour, ec="#333333", lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)
    for a, b in EDGES:
        (x1, y1, *_), (x2, y2, *_) = BOXES[a], BOXES[b]
        dx, dy = x2 - x1, y2 - y1
        start = edge_point(x1, y1, dx, dy)
        end = edge_point(x2, y2, -dx, -dy)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                     shrinkA=0, shrinkB=0, color="#444444", lw=1.1))
    ax.text(4.8, 4.3, "Normal data only (no labels) is used to train the detectors", ha="center",
            fontsize=10, style="italic")
    for label, colour, x in [("Data pipeline", "#dbe9f6", 1.2), ("Detectors", "#fde2c8", 2.9),
                             ("Decision layer", "#e2f0d9", 4.4), ("Outputs", "#f4d6e4", 6.1)]:
        ax.add_patch(Rectangle((x - 0.9, 0.35), 0.3, 0.25, fc=colour, ec="#333333"))
        ax.text(x - 0.5, 0.48, label, va="center", fontsize=9)
    ax.set_xlim(0, 14.8)
    ax.set_ylim(-0.85, 5.0)
    ax.set_title("System flow: from raw sensor files to alarms", fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT, dpi=160)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
