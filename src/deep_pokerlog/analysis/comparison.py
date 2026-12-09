
"""Load and validate experiment results for model comparison."""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import t, ttest_1samp


REQUIRED_FILES = (
    "run.json",
    "history.csv",
    "split.json",
)

SUPPORTED_MODELS = ("baseline", "deepproblog")


def load_json(path):
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def discover_experiments(output_dir):
    """
    Discover completed experiment directories.

    Expected structure:
    output_dir/model/fraction_X/seed_Y/
    """
    experiments = []

    for model in SUPPORTED_MODELS:
        model_dir = output_dir / model

        if not model_dir.exists():
            continue

        for run_dir in sorted(model_dir.glob("fraction_*/seed_*")):
            missing = [
                filename
                for filename in REQUIRED_FILES
                if not (run_dir / filename).is_file()
            ]

            if missing:
                print(
                    f"[WARNING] Incomplete experiment {run_dir}: "
                    f"missing {missing}"
                )
                continue

            experiments.append(load_experiment(run_dir))

    return experiments


def load_experiment(run_dir):
    """Load metadata, training history and selected checkpoint metrics."""

    metadata = load_json(run_dir / "run.json")
    split = load_json(run_dir / "split.json")
    history = pd.read_csv(run_dir / "history.csv")

    if history.empty:
        raise ValueError(f"Empty training history: {run_dir}")

    required_columns = {
        "epoch",
        "train_loss",
        "valid_loss",
        "train_accuracy",
        "valid_accuracy",
        "train_macro_f1",
        "valid_macro_f1",
    }

    missing_columns = required_columns - set(history.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in {run_dir / 'history.csv'}: "
            f"{sorted(missing_columns)}"
        )

    # Select the epoch with the lowest validation loss.
    best_index = history["valid_loss"].idxmin()
    best = history.loc[best_index]

    return {
        "model": metadata["model"],
        "fraction": float(metadata["fraction"]),
        "seed": int(metadata["seed"]),
        "run_dir": run_dir,
        "metadata": metadata,
        "split": split,
        "history": history,
        "best_epoch": int(best["epoch"]),
        "train_loss": float(best["train_loss"]),
        "valid_loss": float(best["valid_loss"]),
        "train_accuracy": float(best["train_accuracy"]),
        "valid_accuracy": float(best["valid_accuracy"]),
        "train_macro_f1": float(best["train_macro_f1"]),
        "valid_macro_f1": float(best["valid_macro_f1"]),
    }



def validate_comparability(experiments):
    """
    Verify that experiments use compatible datasets and subsets.

    Validation and test CSV hashes must match across all experiments.
    Models trained with the same fraction and seed must use the same
    training CSV and exactly the same training indices.
    """

    errors = []

    if not experiments:
        return ["No complete experiments found."]

    reference = experiments[0]

    for experiment in experiments:
        current_split = experiment["split"]
        reference_split = reference["split"]

        # Validation and test datasets must be identical.
        for split_name in ("valid", "test"):
            reference_hash = reference_split.get(
                "csv_sha256", {}
            ).get(split_name)

            current_hash = current_split.get(
                "csv_sha256", {}
            ).get(split_name)

            if not reference_hash or not current_hash:
                errors.append(
                    f"Missing {split_name} CSV hash in "
                    f"{experiment['run_dir']}"
                )
            elif current_hash != reference_hash:
                errors.append(
                    f"{split_name} dataset mismatch in "
                    f"{experiment['run_dir']}"
                )

        # Same training subset must be used by both models
        # at the same fraction and seed.
        for other in experiments:
            same_experiment = (
                other["fraction"] == experiment["fraction"]
                and other["seed"] == experiment["seed"]
                and other["model"] != experiment["model"]
            )

            if same_experiment:
                train_hash = current_split.get("csv_sha256", {}).get("train")
                other_train_hash = other["split"].get("csv_sha256", {}).get("train")
                if not train_hash or not other_train_hash:
                    errors.append(
                        f"Missing train CSV hash for fraction {experiment['fraction']} "
                        f"and seed {experiment['seed']}."
                    )
                elif train_hash != other_train_hash:
                    errors.append(
                        f"train dataset mismatch: {experiment['model']} vs {other['model']} "
                        f"at fraction {experiment['fraction']}."
                    )
                if (
                    not current_split.get("train_indices")
                    or not other["split"].get("train_indices")
                    or current_split.get("train_indices")
                    != other["split"].get("train_indices")
                ):
                    errors.append(
                        f"Training subset mismatch: "
                        f"{experiment['model']} vs {other['model']} "
                        f"at fraction {experiment['fraction']}."
                    )

    return errors


def build_comparison_dataframe(experiments):
    """Convert experiment results into a comparison DataFrame."""

    columns = [
        "model",
        "fraction",
        "seed",
        "best_epoch",
        "train_loss",
        "valid_loss",
        "train_accuracy",
        "valid_accuracy",
        "train_macro_f1",
        "valid_macro_f1",
    ]

    rows = []

    for experiment in experiments:
        rows.append({
            "model": experiment["model"],
            "fraction": experiment["fraction"],
            "seed": experiment["seed"],
            "best_epoch": experiment["best_epoch"],
            "train_loss": experiment["train_loss"],
            "valid_loss": experiment["valid_loss"],
            "train_accuracy": experiment["train_accuracy"],
            "valid_accuracy": experiment["valid_accuracy"],
            "train_macro_f1": experiment["train_macro_f1"],
            "valid_macro_f1": experiment["valid_macro_f1"],
        })

    return pd.DataFrame(rows, columns=columns)


def build_comparison(output_dir):
    """Load experiments and return a validated comparison dataset."""

    experiments = discover_experiments(output_dir)

    errors = validate_comparability(experiments)

    if errors:
        message = "\n".join(f"- {error}" for error in errors)
        raise ValueError(
            f"Experiments are not directly comparable:\n{message}"
        )

    return experiments


def aggregate_comparison(df):
    """Aggregate experiment metrics by model and training fraction."""

    metrics = [
        "best_epoch",
        "train_loss",
        "valid_loss",
        "train_accuracy",
        "valid_accuracy",
        "train_macro_f1",
        "valid_macro_f1",
    ]

    if df.empty:
        columns = ["model", "fraction", "n_experiments"]

        for metric in metrics:
            columns.extend([f"{metric}_mean", f"{metric}_std"])

        return pd.DataFrame(columns=columns)

    aggregation = {
        "n_experiments": ("seed", "count"),
    }

    for metric in metrics:
        aggregation[f"{metric}_mean"] = (metric, "mean")
        aggregation[f"{metric}_std"] = (metric, "std")

    # Summarize repeated seeds separately for each model and fraction.
    return (
        df.groupby(["model", "fraction"])
        .agg(**aggregation)
        .reset_index()
    )


def build_paired_comparison(df):
    """Compare Baseline and DeepProbLog on matching seeds and fractions."""

    metrics = [
        "valid_loss",
        "valid_accuracy",
        "valid_macro_f1",
        "best_epoch",
    ]

    columns = ["fraction", "seed"]

    for metric in metrics:
        columns.extend([
            f"baseline_{metric}",
            f"deepproblog_{metric}",
            f"delta_{metric}",
        ])

    if df.empty:
        return pd.DataFrame(columns=columns)

    baseline = (
        df[df["model"] == "baseline"]
        [["fraction", "seed"] + metrics]
        .copy()
    )

    deepproblog = (
        df[df["model"] == "deepproblog"]
        [["fraction", "seed"] + metrics]
        .copy()
    )

    # Compare only runs that share both the training fraction and the seed.
    paired = baseline.merge(
        deepproblog,
        on=["fraction", "seed"],
        how="inner",
        suffixes=("_baseline", "_deepproblog"),
        validate="one_to_one",
    )

    result = paired[["fraction", "seed"]].copy()

    for metric in metrics:
        result[f"baseline_{metric}"] = paired[f"{metric}_baseline"]
        result[f"deepproblog_{metric}"] = paired[f"{metric}_deepproblog"]

        # A positive delta means the DeepProbLog value is higher.
        result[f"delta_{metric}"] = (
            paired[f"{metric}_deepproblog"]
            - paired[f"{metric}_baseline"]
        )

    return result.sort_values(
        ["fraction", "seed"]
    ).reset_index(drop=True)


def analyze_paired_comparison(df):
    """Perform paired statistical analysis for each training fraction."""

    metrics = [
        "valid_loss",
        "valid_accuracy",
        "valid_macro_f1",
    ]

    columns = [
        "fraction",
        "metric",
        "n",
        "mean_delta",
        "std_delta",
        "ci_lower",
        "ci_upper",
        "p_value",
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    rows = []

    for fraction, group in df.groupby("fraction"):
        for metric in metrics:
            delta_column = f"delta_{metric}"

            if delta_column not in group.columns:
                raise ValueError(
                    f"Missing column: {delta_column}"
                )

            differences = (
                group[delta_column]
                .dropna()
                .astype(float)
            )

            n = len(differences)

            mean_delta = float(differences.mean())

            # One matched seed gives a difference, but not a sample standard deviation.
            if n < 2:
                std_delta = float("nan")
                ci_lower = float("nan")
                ci_upper = float("nan")
                p_value = float("nan")

            else:
                std_delta = float(differences.std(ddof=1))

                if std_delta == 0:
                    # All paired differences are identical.
                    ci_lower = mean_delta
                    ci_upper = mean_delta
                    p_value = 1.0 if mean_delta == 0 else 0.0

                else:
                    # Use paired differences to estimate a 95% t-interval around the mean.
                    standard_error = std_delta / (n ** 0.5)

                    critical_value = t.ppf(
                        0.975,
                        df=n - 1
                    )

                    margin = critical_value * standard_error

                    ci_lower = mean_delta - margin
                    ci_upper = mean_delta + margin

                    # Test whether the mean paired difference is zero.
                    test_result = ttest_1samp(
                        differences,
                        popmean=0.0
                    )

                    p_value = float(test_result.pvalue)

            rows.append({
                "fraction": fraction,
                "metric": metric,
                "n": n,
                "mean_delta": mean_delta,
                "std_delta": std_delta,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "p_value": p_value,
            })

    return pd.DataFrame(rows, columns=columns)


def run_comparison(output_dir):
    """Run the complete experiment comparison pipeline and save CSV results."""

    output_dir = Path(output_dir)

    # Load and validate experiments.
    experiments = build_comparison(output_dir)

    # Build individual experiment results.
    raw_df = build_comparison_dataframe(experiments)

    # Aggregate results by model and training fraction.
    aggregated_df = aggregate_comparison(raw_df)

    # Compare models using matching seeds and fractions.
    paired_df = build_paired_comparison(raw_df)

    # Perform statistical analysis.
    statistics_df = analyze_paired_comparison(paired_df)

    # Create comparison output directory.
    comparison_dir = output_dir / "results"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # Export results.
    raw_df.to_csv(
        comparison_dir / "comparison_raw.csv",
        index=False,
    )

    aggregated_df.to_csv(
        comparison_dir / "comparison_aggregated.csv",
        index=False,
    )

    paired_df.to_csv(
        comparison_dir / "comparison_paired.csv",
        index=False,
    )

    statistics_df.to_csv(
        comparison_dir / "comparison_statistics.csv",
        index=False,
    )

    return {
        "raw": raw_df,
        "aggregated": aggregated_df,
        "paired": paired_df,
        "statistics": statistics_df,
        "output_dir": comparison_dir,
    }
