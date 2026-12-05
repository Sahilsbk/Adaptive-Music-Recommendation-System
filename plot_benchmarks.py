
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = BASE_DIR / "docs" / "benchmarks"

RESULTS_PATH = BENCHMARK_DIR / "synthetic_model_results.csv"
CONFUSION_PATH = BENCHMARK_DIR / "random_forest_confusion_matrix.csv"

BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2563EB"
GREEN = "#059669"
ORANGE = "#EA580C"
PURPLE = "#7C3AED"
GRAY = "#64748B"

results = pd.read_csv(RESULTS_PATH)

short_names = {
    "Majority Class Baseline": "Majority\nBaseline",
    "Gaussian Naive Bayes": "Gaussian\nNaive Bayes",
    "Logistic Regression": "Logistic\nRegression",
    "Decision Tree": "Decision\nTree",
    "Random Forest": "Random\nForest",
}

labels = [
    short_names.get(name, name)
    for name in results["Model"]
]

x = np.arange(len(labels))


def save_figure(fig, filename, note=None):
    if note:
        fig.text(
            0.5, 0.015, note,
            ha="center",
            fontsize=9,
            color=GRAY,
        )
        fig.tight_layout(rect=[0, 0.05, 1, 1])
    else:
        fig.tight_layout()

    output = BENCHMARK_DIR / filename

    fig.savefig(
        output,
        dpi=250,
        bbox_inches="tight",
        pad_inches=0.2,
    )

    plt.close(fig)
    print(f"Generated: {output.name}")


def annotate_bars(ax, bars, decimals=2, suffix=""):
    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{height:.{decimals}f}{suffix}",
            (
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


# --------------------------------------------------
# 1. Model accuracy comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

width = 0.34

bars_cv = ax.bar(
    x - width / 2,
    results["CV Accuracy (%)"],
    width,
    label="5-Fold CV Accuracy",
    color=BLUE,
    yerr=results["CV Accuracy SD (pp)"],
    capsize=4,
)

bars_test = ax.bar(
    x + width / 2,
    results["Test Accuracy (%)"],
    width,
    label="Holdout Accuracy",
    color=GREEN,
)

for bar, sd in zip(
    bars_cv,
    results["CV Accuracy SD (pp)"],
):
    ax.annotate(
        f"{bar.get_height():.2f}%",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + sd,
        ),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )

annotate_bars(ax, bars_test, suffix="%")

ax.set_title("Mood Classification: Model Accuracy")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x, labels)
ax.set_ylim(0, 100)
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)

save_figure(
    fig,
    "model_accuracy.png",
    "Synthetic benchmark: 2,999 unique samples, "
    "2,399 training samples, 600 holdout samples. "
    "Error bars represent CV standard deviation.",
)


# --------------------------------------------------
# 2. Classification metrics comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))

width = 0.24

bars_precision = ax.bar(
    x - width,
    results["Test Precision (%)"],
    width,
    label="Macro Precision",
    color=BLUE,
)

bars_recall = ax.bar(
    x,
    results["Test Recall (%)"],
    width,
    label="Macro Recall",
    color=GREEN,
)

bars_f1 = ax.bar(
    x + width,
    results["Test F1 (%)"],
    width,
    label="Macro F1",
    color=PURPLE,
)

for bars in [bars_precision, bars_recall, bars_f1]:
    annotate_bars(ax, bars, decimals=1, suffix="%")

ax.set_title("Holdout Classification Metrics")
ax.set_ylabel("Score (%)")
ax.set_xticks(x, labels)
ax.set_ylim(0, 100)
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)

save_figure(
    fig,
    "classification_metrics.png",
    "Macro-averaged metrics on 600 held-out "
    "synthetic samples.",
)


# --------------------------------------------------
# 3. Random Forest confusion matrix
# --------------------------------------------------

confusion = pd.read_csv(
    CONFUSION_PATH,
    index_col=0,
)

matrix = confusion.to_numpy(dtype=int)

assert matrix.shape == (3, 3)
assert matrix.sum() == 600

row_labels = [
    str(label).replace("Actual ", "").capitalize()
    for label in confusion.index
]

column_labels = [
    str(label).replace("Predicted ", "").capitalize()
    for label in confusion.columns
]

row_totals = matrix.sum(axis=1, keepdims=True)
percentages = matrix / row_totals * 100

fig, ax = plt.subplots(figsize=(8, 7))

image = ax.imshow(
    matrix,
    cmap="Blues",
    vmin=0,
    vmax=matrix.max(),
)

fig.colorbar(
    image,
    ax=ax,
    shrink=0.8,
    label="Number of samples",
)

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        text_color = (
            "white"
            if matrix[i, j] > matrix.max() / 2
            else "#0F172A"
        )

        ax.text(
            j,
            i,
            f"{matrix[i, j]}\n({percentages[i, j]:.1f}%)",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=text_color,
        )

accuracy = np.trace(matrix) / matrix.sum() * 100

ax.set_title(
    f"Random Forest Confusion Matrix\n"
    f"Holdout Accuracy: {accuracy:.2f}%"
)

ax.set_xticks(np.arange(3), column_labels)
ax.set_yticks(np.arange(3), row_labels)

ax.set_xlabel("Predicted Mood")
ax.set_ylabel("Actual Mood")
ax.grid(False)

save_figure(
    fig,
    "confusion_matrix.png",
    "Synthetic holdout dataset: 200 samples per class. "
    "Percentages are normalized by actual class.",
)


# --------------------------------------------------
# 4. Model training time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

colors = [
    GRAY,
    BLUE,
    GREEN,
    ORANGE,
    PURPLE,
]

bars = ax.bar(
    x,
    results["Training (ms)"],
    color=colors,
    width=0.6,
)

ax.set_yscale("log")

annotate_bars(
    ax,
    bars,
    decimals=2,
    suffix=" ms",
)

ax.set_title("Model Training Time Comparison")
ax.set_ylabel("Training Time (ms, logarithmic scale)")
ax.set_xticks(x, labels)
ax.set_ylim(
    0.8,
    results["Training (ms)"].max() * 2.5,
)

ax.grid(axis="x", visible=False)

save_figure(
    fig,
    "training_time.png",
    "Measured on Apple Silicon using 2,399 "
    "synthetic training samples. Lower is better.",
)


# --------------------------------------------------
# 5. Model inference latency
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

width = 0.34

bars_single = ax.bar(
    x - width / 2,
    results["Single Inference (ms)"],
    width,
    color=BLUE,
    label="Single-Sample Inference",
)

bars_batch = ax.bar(
    x + width / 2,
    results["Batch Inference (ms)"],
    width,
    color=GREEN,
    label="600-Sample Batch Inference",
)

annotate_bars(ax, bars_single, decimals=3)
annotate_bars(ax, bars_batch, decimals=3)

ax.set_title("Model Inference Latency")
ax.set_ylabel("Inference Time (ms)")
ax.set_xticks(x, labels)

ax.set_ylim(
    0,
    results["Batch Inference (ms)"].max() * 1.25,
)

ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)

save_figure(
    fig,
    "inference_latency.png",
    "Average measured latency on Apple Silicon. "
    "Batch latency represents the entire 600-sample batch.",
)


# --------------------------------------------------
# 6. Contextual bandit learning
# --------------------------------------------------

# Recorded results from test_bandit_integration.py.
# These are controlled experimental measurements,
# not real-world user engagement statistics.

track_labels = [
    "Track A",
    "Track B",
    "Track C",
    "Track D",
    "Track E",
]

before = np.array([
    85.20,
    3.00,
    3.70,
    4.60,
    3.50,
])

after = np.array([
    3.00,
    3.70,
    4.60,
    3.50,
    85.20,
])

assert np.isclose(before.sum(), 100)
assert np.isclose(after.sum(), 100)

track_x = np.arange(len(track_labels))

fig, ax = plt.subplots(figsize=(11, 6))

width = 0.34

bars_before = ax.bar(
    track_x - width / 2,
    before,
    width,
    color=GRAY,
    label="Before Learning",
)

bars_after = ax.bar(
    track_x + width / 2,
    after,
    width,
    color=GREEN,
    label="After Learning",
)

annotate_bars(
    ax,
    bars_before,
    decimals=1,
    suffix="%",
)

annotate_bars(
    ax,
    bars_after,
    decimals=1,
    suffix="%",
)

ax.set_title(
    "Contextual Bandit: Adaptive Track Selection"
)

ax.set_ylabel("Selection Frequency (%)")
ax.set_xticks(track_x, track_labels)
ax.set_ylim(0, 105)
ax.legend(loc="upper center")

ax.grid(axis="x", visible=False)

save_figure(
    fig,
    "bandit_learning.png",
    "Controlled MongoDB integration experiment: "
    "Track E selection increased from 3.5% to 85.2%. "
    "Not real-world engagement.",
)


print("\n===== ALL 6 BENCHMARK GRAPHS GENERATED =====")
print("Output directory:", BENCHMARK_DIR)
print("No databases or trained models modified.")
