
"""Generate visualizations for experiment comparison results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import json

def _save_figure(fig, path):
    """Save a figure and release its resources."""
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)



def _plot_performance(aggregated, plots_dir):
    """Plot validation accuracy and macro F1 in separate panels."""

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    metrics = [
        ("valid_accuracy", "Validation Accuracy"),
        ("valid_macro_f1", "Validation Macro-F1"),
    ]

    colors = {
        "baseline": "tab:blue",
        "deepproblog": "tab:orange",
    }

    markers = {
        "baseline": "o",
        "deepproblog": "s",
    }

    for ax, (metric, title) in zip(axes, metrics):
        for model in ("baseline", "deepproblog"):
            model_data = aggregated[
                aggregated["model"] == model
            ].sort_values("fraction")

            x = model_data["fraction"]
            y = model_data[f"{metric}_mean"]

            ax.plot(
                x,
                y,
                marker=markers[model],
                color=colors[model],
                linestyle="-",
                label=model,
            )

            # Show error bars only when standard deviation is available.
            std_column = f"{metric}_std"
            valid_std = model_data[std_column].notna()

            if valid_std.any():
                ax.errorbar(
                    x[valid_std],
                    y[valid_std],
                    yerr=model_data.loc[valid_std, std_column],
                    fmt="none",
                    color=colors[model],
                    capsize=4,
                )

        ax.set_title(title)
        ax.set_xlabel("Training Fraction")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.set_xticks(sorted(aggregated["fraction"].unique()))
        ax.grid(True, alpha=0.3)
        ax.legend(title="Model")

    fig.suptitle("Validation Performance vs Training Fraction")

    _save_figure(fig, plots_dir / "performance.png")




def _plot_loss(aggregated, plots_dir):
    """Plot validation loss across training fractions."""

    fig, ax = plt.subplots(figsize=(9, 6))

    colors = {
        "baseline": "tab:blue",
        "deepproblog": "tab:orange",
    }

    markers = {
        "baseline": "o",
        "deepproblog": "s",
    }

    for model in ("baseline", "deepproblog"):
        model_data = aggregated[
            aggregated["model"] == model
        ].sort_values("fraction")

        x = model_data["fraction"]
        y = model_data["valid_loss_mean"]

        ax.plot(
            x,
            y,
            marker=markers[model],
            color=colors[model],
            linestyle="-",
            label=model,
        )

        valid_std = model_data["valid_loss_std"].notna()

        if valid_std.any():
            ax.errorbar(
                x[valid_std],
                y[valid_std],
                yerr=model_data.loc[valid_std, "valid_loss_std"],
                fmt="none",
                color=colors[model],
                capsize=4,
            )

    ax.set_title("Validation Loss vs Training Fraction")
    ax.set_xlabel("Training Fraction")
    ax.set_ylabel("Validation Loss (lower is better)")
    ax.set_xticks(sorted(aggregated["fraction"].unique()))
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model")

    if ("n_experiments" in aggregated.columns
    and (aggregated["n_experiments"] <= 1).any()):
        ax.text(
            0.5,
            0.97,
            "Only one seed per configuration (n=1)",
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
        )

    _save_figure(fig, plots_dir / "loss_comparison.png")



def _plot_paired_differences(paired, plots_dir):
    """Plot paired differences in separate panels for each metric."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    metrics = [
        (
            "valid_loss",
            "Validation Loss",
            "Lower is better",
            "DeepProbLog better below zero",
        ),
        (
            "valid_accuracy",
            "Validation Accuracy",
            "Higher is better",
            "DeepProbLog better above zero",
        ),
        (
            "valid_macro_f1",
            "Validation Macro-F1",
            "Higher is better",
            "DeepProbLog better above zero",
        ),
    ]

    if paired.empty:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No matched experiments available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
    else:
        for ax, (metric, title, preference, interpretation) in zip(
            axes, metrics
        ):
            delta_column = f"delta_{metric}"

            # Average the matched model differences separately for each fraction.
            summary = (
                paired.groupby("fraction")[delta_column]
                .agg(["mean", "std", "count"])
                .reset_index()
                .sort_values("fraction")
            )

            ax.plot(
                summary["fraction"],
                summary["mean"],
                marker="o",
                linestyle="-",
                color="tab:blue",
                label="Mean difference",
            )

            # Show error bars only when multiple paired observations exist.
            valid_std = summary["std"].notna()

            if valid_std.any():
                ax.errorbar(
                    summary.loc[valid_std, "fraction"],
                    summary.loc[valid_std, "mean"],
                    yerr=summary.loc[valid_std, "std"],
                    fmt="none",
                    color="tab:blue",
                    capsize=4,
                )

            ax.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=1,
            )

            ax.set_title(title)
            ax.set_xlabel("Training Fraction")
            ax.set_xticks(sorted(paired["fraction"].unique()))
            ax.grid(True, alpha=0.3)

            ax.text(
                0.5,
                0.97,
                f"{preference}\n{interpretation}",
                ha="center",
                va="top",
                transform=ax.transAxes,
                fontsize=8,
            )

        axes[0].set_ylabel("Difference (DeepProbLog - Baseline)")

    fig.suptitle("Paired Performance Differences")

    _save_figure(fig, plots_dir / "performance_differences.png")



def _plot_training_stability(raw, aggregated, plots_dir):
    """Show individual experiment results without implying stability."""

    fig, ax = plt.subplots(figsize=(9, 6))

    metric = "valid_macro_f1"

    offsets = {
        "baseline": -0.015,
        "deepproblog": 0.015,
    }

    markers = {
        "baseline": "o",
        "deepproblog": "s",
    }

    for model in ("baseline", "deepproblog"):
        model_data = raw[
            raw["model"] == model
        ].sort_values(["fraction", "seed"])

        x_values = (
            model_data["fraction"].astype(float)
            + offsets[model]
        )

        ax.scatter(
            x_values,
            model_data[metric],
            marker=markers[model],
            s=90,
            alpha=0.8,
            label=model,
        )

        for x, y, seed in zip(
            x_values,
            model_data[metric],
            model_data["seed"],
        ):
            ax.annotate(
                f"seed {seed}",
                (x, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_title("Individual Experiment Results")
    ax.set_xlabel("Training Fraction")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_xticks(sorted(raw["fraction"].unique()))
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model")

    if raw["seed"].nunique() == 1:
        ax.text(
            0.5,
            0.97,
            "Only one seed available: stability cannot be assessed",
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
        )

    _save_figure(fig, plots_dir / "training_stability.png")


def generate_comparison_plots(output_dir):
    """Generate and save all comparison plots."""

    output_dir = Path(output_dir)
    results_dir = output_dir / "results"

    raw_path = results_dir / "comparison_raw.csv"
    aggregated_path = results_dir / "comparison_aggregated.csv"
    paired_path = results_dir / "comparison_paired.csv"

    required_files = [
        raw_path,
        aggregated_path,
        paired_path,
    ]

    missing = [
        path.name for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing comparison files in {results_dir}: {missing}"
        )

    raw = pd.read_csv(raw_path)
    aggregated = pd.read_csv(aggregated_path)
    paired = pd.read_csv(paired_path)

    if raw.empty or aggregated.empty:
        raise ValueError("Comparison results are empty.")

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _plot_performance(aggregated, plots_dir)
    _plot_loss(aggregated, plots_dir)
    _plot_paired_differences(paired, plots_dir)
    _plot_training_stability(raw, aggregated, plots_dir)
    
    learning_curves_generated = _plot_learning_curves(output_dir,plots_dir)
    confusion_matrices_generated = _plot_confusion_matrices(output_dir,plots_dir)
    timing_generated = _plot_timing_comparison(output_dir,plots_dir)

    result = {
        "performance": plots_dir / "performance.png",
        "loss": plots_dir / "loss_comparison.png",
        "differences": plots_dir / "performance_differences.png",
        "stability": plots_dir / "training_stability.png",
    }

    if learning_curves_generated:
        result["training_curves"] = plots_dir / "training_curves.png"
        result["validation_curves"] = plots_dir / "validation_curves.png"

    if timing_generated:
        result["training_time"] = plots_dir / "training_time.png"
        result["inference_time"] = plots_dir / "inference_time.png"

    return result


def _plot_learning_curves(output_dir, plots_dir):
    """Plot training and validation loss across epochs."""

    output_dir = Path(output_dir)

    history_files = sorted(
        output_dir.glob("*/fraction_*/seed_*/history.csv")
    )

    if not history_files:
        return False

    required_columns = {"epoch", "train_loss", "valid_loss"}
    experiments = []

    for history_path in history_files:
        history = pd.read_csv(history_path)

        missing = required_columns - set(history.columns)
        if missing:
            raise ValueError(
                f"Missing columns in {history_path}: {sorted(missing)}"
            )

        # Recover model, fraction and seed from the saved run's folder structure.
        model = history_path.parents[2].name
        fraction_name = history_path.parents[1].name
        seed = history_path.parent.name

        try:
            fraction = float(fraction_name.replace("fraction_", ""))
        except ValueError as exc:
            raise ValueError(
                f"Invalid fraction folder: {fraction_name}"
            ) from exc

        experiments.append({
            "model": model,
            "fraction": fraction,
            "seed": seed,
            "history": history.sort_values("epoch"),
        })

    fractions = sorted({
        experiment["fraction"] for experiment in experiments
    })

    metrics = [
        ("train_loss", "Training Loss", "training_curves.png"),
        ("valid_loss", "Validation Loss", "validation_curves.png"),
    ]

    for metric, title, filename in metrics:
        fig, axes = plt.subplots(
            1,
            len(fractions),
            figsize=(6 * len(fractions), 5),
            squeeze=False,
        )

        for ax, fraction in zip(axes[0], fractions):
            fraction_experiments = [
                experiment
                for experiment in experiments
                if experiment["fraction"] == fraction
            ]

            for experiment in fraction_experiments:
                history = experiment["history"]

                ax.plot(
                    history["epoch"],
                    history[metric],
                    marker="o",
                    markersize=3,
                    label=(
                        f"{experiment['model']} "
                        f"(seed {experiment['seed']})"
                    ),
                )

            ax.set_title(f"Training Fraction: {fraction:.0%}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.suptitle(f"{title} Across Epochs")
        _save_figure(fig, plots_dir / filename)
    return True


def _plot_confusion_matrices(output_dir, plots_dir):
    """Plot test confusion matrices for each model and training fraction."""

    output_dir = Path(output_dir)

    confusion_files = sorted(
        output_dir.glob(
            "*/fraction_*/seed_*/evaluation/test/confusion.csv"
        )
    )

    if not confusion_files:
        return False

    experiments = {}

    for path in confusion_files:
        model = path.parents[4].name
        fraction_name = path.parents[3].name
        seed = path.parents[2].name

        try:
            fraction = float(fraction_name.replace("fraction_", ""))
        except ValueError as exc:
            raise ValueError(
                f"Invalid fraction folder: {fraction_name}"
            ) from exc

        confusion = pd.read_csv(path)

        required_columns = {"actual", "predicted", "count"}
        missing = required_columns - set(confusion.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {path}: {sorted(missing)}"
            )

        # Convert saved (actual, predicted, count) rows back into a matrix.
        matrix = confusion.pivot(
            index="actual",
            columns="predicted",
            values="count",
        )

        classes = ["player1", "draw", "player2"]

        # Keep the same outcome order in every plot, including absent classes.
        matrix = matrix.reindex(
            index=classes,
            columns=classes,
            fill_value=0,
        )

        experiments[(fraction, seed, model)] = matrix

    configurations = sorted({
        (fraction, seed)
        for fraction, seed, _ in experiments
    })

    models = ("baseline", "deepproblog")

    fig, axes = plt.subplots(
        len(configurations),
        len(models),
        figsize=(11, 5 * len(configurations)),
        squeeze=False,
    )

    for row, (fraction, seed) in enumerate(configurations):
        for column, model in enumerate(models):
            ax = axes[row, column]
            matrix = experiments.get((fraction, seed, model))

            if matrix is None:
                ax.text(
                    0.5,
                    0.5,
                    "Confusion matrix unavailable",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue

            image = ax.imshow(matrix.values, cmap="Blues")

            ax.set_xticks(range(3), matrix.columns)
            ax.set_yticks(range(3), matrix.index)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(
                f"{model} — {fraction:.0%} training data"
            )

            for i in range(3):
                for j in range(3):
                    ax.text(
                        j,
                        i,
                        str(int(matrix.iloc[i, j])),
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if matrix.iloc[i, j] > matrix.values.max() / 2
                            else "black"
                        ),
                    )

            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Test Set Confusion Matrices", fontsize=14)
    _save_figure(fig, plots_dir / "confusion_matrices.png")

    return True

def _plot_timing_comparison(output_dir, plots_dir):
    """Plot training and inference times for each experiment."""

    output_dir = Path(output_dir)
    training = {}
    inference = {}

    for path in output_dir.glob("*/fraction_*/seed_*/history.csv"):
        model = path.parents[2].name
        fraction = float(path.parents[1].name.replace("fraction_", ""))

        history = pd.read_csv(path)

        if "total_train_seconds" in history.columns and not history.empty:
            training[(fraction, model)] = (
                history["total_train_seconds"].iloc[-1] / 60
            )

    for path in output_dir.glob(
        "*/fraction_*/seed_*/evaluation/test/timing.json"
    ):
        model = path.parents[4].name
        fraction = float(path.parents[3].name.replace("fraction_", ""))

        with path.open(encoding="utf-8") as file:
            timing = json.load(file)

        inference[(fraction, model)] = timing["inference_seconds"]

    models = ["baseline", "deepproblog"]

    def plot_metric(values, ylabel, filename, title):
        if not values:
            return False

        fractions = sorted({fraction for fraction, _ in values})
        x = list(range(len(fractions)))
        width = 0.35

        fig, ax = plt.subplots(figsize=(9, 5))

        for index, model in enumerate(models):
            offset = (index - 0.5) * width
            heights = [
                values.get((fraction, model), 0)
                for fraction in fractions
            ]

            ax.bar(
                [position + offset for position in x],
                heights,
                width,
                label=model,
            )

        ax.set_xticks(x, [f"{fraction:.0%}" for fraction in fractions])
        ax.set_xlabel("Training data fraction")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        _save_figure(fig, plots_dir / filename)
        return True

    training_generated = plot_metric(
        training,
        "Training time (minutes)",
        "training_time.png",
        "Total Training Time",
    )

    inference_generated = plot_metric(
        inference,
        "Inference time (seconds)",
        "inference_time.png",
        "Test Inference Time",
    )

    return training_generated or inference_generated
