"""Compact, slide-ready figures built from saved training and test results.

The figures use the same model names and colors everywhere, large fonts and
vector PDF output so they can be included directly in the Beamer slides.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ("baseline", "deepproblog")
LABELS = {"baseline": "CNN baseline", "deepproblog": "DeepProbLog"}
COLORS = {"baseline": "#3B6FB6", "deepproblog": "#008C82"}
OUTCOMES = ("player1", "draw", "player2")
OUTCOME_LABELS = ("P1 wins", "Draw", "P2 wins")
INK = "#17324D"

STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": "#9AA4AE",
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E3E7EB",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _run_dir(output_dir, model, fraction, seed):
    return Path(output_dir) / model / f"fraction_{fraction}" / f"seed_{seed}"


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _load_test(output_dir, fractions, seed):
    rows = {}
    for model in MODELS:
        for fraction in fractions:
            folder = _run_dir(output_dir, model, fraction, seed) / "evaluation" / "test"
            metrics_path = folder / "metrics.json"
            timing_path = folder / "timing.json"
            if not metrics_path.is_file() or not timing_path.is_file():
                raise FileNotFoundError(
                    f"Missing test evaluation for {model} at fraction {fraction}: {folder}"
                )
            with metrics_path.open(encoding="utf-8") as file:
                metrics = json.load(file)
            with timing_path.open(encoding="utf-8") as file:
                timing = json.load(file)
            rows[(model, fraction)] = {"metrics": metrics, "timing": timing}
    return rows


def plot_learning(output_dir, fractions, seed, path):
    """Train/validation accuracy per epoch: one row per model, one column per fraction."""
    fig, axes = plt.subplots(2, len(fractions), figsize=(6.4, 3.3),
                             sharex=True, sharey=True, squeeze=False)
    for row, model in enumerate(MODELS):
        color = COLORS[model]
        for col, fraction in enumerate(fractions):
            ax = axes[row, col]
            history = pd.read_csv(_run_dir(output_dir, model, fraction, seed) / "history.csv")
            # The vertical marker shows the epoch selected by minimum validation loss.
            best = int(history.loc[history["valid_loss"].idxmin(), "epoch"])
            ax.plot(history["epoch"], history["train_accuracy"] * 100, color=color,
                    linestyle="--", linewidth=1.1)
            ax.plot(history["epoch"], history["valid_accuracy"] * 100, color=color,
                    linewidth=1.5, marker="o", markersize=1.8)
            ax.axvline(best, color="#9AA4AE", linestyle=":", linewidth=1.0)
            ax.set_xticks([1, 10, 20])
            ax.set_ylim(30, 100)
            ax.set_yticks([40, 70, 100])
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(f"{fraction:.0%} training data")
            if row == len(MODELS) - 1:
                ax.set_xlabel("Epoch", fontsize=8)
        axes[row, 0].set_ylabel(f"{LABELS[model]}\naccuracy (%)", color=color,
                                fontsize=8, fontweight="bold")
    handles = [
        plt.Line2D([], [], color="#56616D", linestyle="--", linewidth=1.1, label="train"),
        plt.Line2D([], [], color="#56616D", linewidth=1.5, marker="o", markersize=1.8,
                   label="validation"),
        plt.Line2D([], [], color="#9AA4AE", linestyle=":", linewidth=1.0,
                   label="selected checkpoint"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(h_pad=0.5, w_pad=0.4)
    return _save(fig, path)


def _duration(hours):
    return f"{hours * 60:.0f}m" if hours < 1 else f"{hours:.1f}h"


def plot_accuracy_by_fraction(test, fractions, pairs, path):
    """Test accuracy against the number of training pairs."""
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    x = np.arange(len(fractions))
    for model in MODELS:
        values = [test[(model, f)]["metrics"]["accuracy"] * 100 for f in fractions]
        ax.plot(x, values, color=COLORS[model], linewidth=2, marker="o",
                markersize=5, label=LABELS[model])
        for xi, value in zip(x, values):
            offset = 7 if model == "baseline" else -12
            if model == "baseline" and xi == 0:
                offset = -12
            if model == "deepproblog" and xi == 0:
                offset = 7
            ax.annotate(f"{value:.1f}", (xi, value), textcoords="offset points",
                        xytext=(0, offset), ha="center", fontsize=8,
                        color=COLORS[model], fontweight="bold")
    ax.set_xticks(x, [f"{p:,}\n({f:.0%})" for p, f in zip(pairs, fractions)])
    ax.set_xlim(-0.35, len(fractions) - 0.65)
    ax.set_ylim(55, 100)
    ax.set_xlabel("Training pairs")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_cost(output_dir, test, fractions, seed, path):
    """Training time (hours) and test inference time per pair (log scale)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.5))
    x = np.arange(len(fractions))
    width = 0.38
    for index, model in enumerate(MODELS):
        offset = (index - 0.5) * width
        hours = []
        for fraction in fractions:
            history = pd.read_csv(_run_dir(output_dir, model, fraction, seed) / "history.csv")
            # The plot reports the total time for both phases across all epochs.
            seconds = history["train_seconds"].sum() + history["valid_seconds"].sum()
            hours.append(seconds / 3600)
        bars = left.bar(x + offset, hours, width, color=COLORS[model], label=LABELS[model])
        left.bar_label(bars, labels=[_duration(h) for h in hours], fontsize=6.5, padding=1.5)

        ms = [test[(model, f)]["timing"]["ms_per_pair"] for f in fractions]
        bars = right.bar(x + offset, ms, width, color=COLORS[model], label=LABELS[model])
        right.bar_label(bars, labels=[f"{v:.2g}" for v in ms], fontsize=7, padding=1.5)

    labels = [f"{f:.0%}" for f in fractions]
    left.set_xticks(x, labels)
    left.set_xlabel("Training data")
    left.set_ylabel("Hours (train + validation)")
    left.set_title("Training, 20 epochs")
    left.set_ylim(0, left.get_ylim()[1] * 1.12)
    left.grid(axis="x", visible=False)
    left.legend(loc="upper left")

    right.set_yscale("log")
    right.set_xticks(x, labels)
    right.set_xlabel("Training data")
    right.set_ylabel("ms per pair (log scale)")
    right.set_title("Test inference")
    right.set_ylim(0.1, 300)
    right.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusions(test, fractions, path):
    """Row-normalized test confusion matrices: rows = fractions, columns = models."""
    fig, axes = plt.subplots(len(fractions), 2, figsize=(4.6, 2.05 * len(fractions)))
    axes = np.atleast_2d(axes)
    for row, fraction in enumerate(fractions):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            matrix = np.asarray(test[(model, fraction)]["metrics"]["confusion"], dtype=float)
            # Each row represents one actual outcome and sums to 100%.
            percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
            ax.imshow(percent, cmap="Blues" if model == "baseline" else "BuGn",
                      vmin=0, vmax=100)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center",
                            fontsize=8, color="white" if percent[i, j] > 55 else INK)
            ax.grid(False)
            ax.set_xticks(range(3), OUTCOME_LABELS if row == len(fractions) - 1 else [])
            ax.set_yticks(range(3), OUTCOME_LABELS if col == 0 else [])
            ax.tick_params(length=0, labelsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(LABELS[model], color=COLORS[model], fontweight="bold")
        axes[row, 0].set_ylabel(f"{fraction:.0%} data\nactual", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("predicted", fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    return _save(fig, path)


def export_slide_figures(output_dir, figures_dir, fractions=(0.2, 0.5, 1.0), seed=69,
                         confusion_fractions=(0.2, 1.0)):
    """Build every slide figure from saved results and return their paths."""
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fractions = tuple(fractions)

    test = _load_test(output_dir, fractions, seed)
    pairs = []
    for fraction in fractions:
        with (_run_dir(output_dir, "baseline", fraction, seed) / "run.json").open(
                encoding="utf-8") as file:
            pairs.append(json.load(file)["train_pairs"])

    with plt.rc_context(STYLE):
        return {
            "learning": plot_learning(output_dir, fractions, seed,
                                      figures_dir / "learning_curves.pdf"),
            "accuracy": plot_accuracy_by_fraction(test, fractions, pairs,
                                                  figures_dir / "accuracy_by_fraction.pdf"),
            "cost": plot_cost(output_dir, test, fractions, seed,
                              figures_dir / "computational_cost.pdf"),
            "confusion": plot_confusions(test, tuple(confusion_fractions),
                                         figures_dir / "confusion_matrices.pdf"),
        }
