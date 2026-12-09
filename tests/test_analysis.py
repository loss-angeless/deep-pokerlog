
from pathlib import Path

from deep_pokerlog.analysis.comparison import (
    discover_experiments,
    validate_comparability,
)


def test_discover_experiments():
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "comparison_v1"

    experiments = discover_experiments(output_dir)

    assert len(experiments) == 6


def test_experiments_are_comparable():
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "comparison_v1"

    experiments = discover_experiments(output_dir)

    errors = validate_comparability(experiments)

    assert errors == []


def test_best_epoch_selection():
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "comparison_v1"

    experiments = discover_experiments(output_dir)

    for experiment in experiments:
        expected_epoch = int(
            experiment["history"]
            .loc[experiment["history"]["valid_loss"].idxmin(), "epoch"]
        )

        assert experiment["best_epoch"] == expected_epoch


def test_detect_different_test_dataset():
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "comparison_v1"

    experiments = discover_experiments(output_dir)
    modified = deepcopy(experiments)

    modified[1]["split"]["csv_sha256"]["test"] = "invalid_hash"

    errors = validate_comparability(modified)

    assert any("test dataset mismatch" in error for error in errors)


def test_detect_different_training_csv_for_matching_models():
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    experiments = discover_experiments(root / "outputs" / "comparison_v1")
    modified = deepcopy(experiments)
    modified[0]["split"]["csv_sha256"]["train"] = "different_training_csv"

    errors = validate_comparability(modified)

    assert any("train dataset mismatch" in error for error in errors)


def test_missing_training_csv_hash_cannot_be_compared():
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    experiments = discover_experiments(root / "outputs" / "comparison_v1")
    modified = deepcopy(experiments)
    modified[0]["split"]["csv_sha256"].pop("train")

    errors = validate_comparability(modified)

    assert any("Missing train CSV hash" in error for error in errors)


def test_missing_training_subset_cannot_be_compared():
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    experiments = discover_experiments(root / "outputs" / "comparison_v1")
    modified = deepcopy(experiments)
    modified[0]["split"].pop("train_indices")

    errors = validate_comparability(modified)

    assert any("Training subset mismatch" in error for error in errors)


def test_analysis_resolves_output_from_project_root(tmp_path, monkeypatch):
    import pandas as pd

    import deep_pokerlog.analysis.comparison as comparison
    import deep_pokerlog.analysis.visualization as visualization
    import deep_pokerlog.scripts.compare_experiments as analysis

    root = tmp_path / "project"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    expected = root / "outputs" / "comparison"
    seen = []

    def fake_comparison(output_dir):
        seen.append(output_dir)
        return {"output_dir": output_dir, "aggregated": pd.DataFrame(), "statistics": pd.DataFrame()}

    def fake_plots(output_dir):
        seen.append(output_dir)
        return {}

    monkeypatch.setattr(analysis, "PROJECT_ROOT", root)
    monkeypatch.setattr(comparison, "run_comparison", fake_comparison)
    monkeypatch.setattr(visualization, "generate_comparison_plots", fake_plots)
    monkeypatch.chdir(elsewhere)

    analysis.run_analysis({"outputs": {"dir": "outputs", "experiment_name": "comparison"}})

    assert seen == [expected, expected]


def test_build_comparison_dataframe():
    from deep_pokerlog.analysis.comparison import build_comparison_dataframe

    experiments = [
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 42,
            "best_epoch": 10,
            "train_loss": 0.2,
            "valid_loss": 0.3,
            "train_accuracy": 0.9,
            "valid_accuracy": 0.85,
            "train_macro_f1": 0.88,
            "valid_macro_f1": 0.83,
        },
        {
            "model": "deepproblog",
            "fraction": 0.5,
            "seed": 42,
            "best_epoch": 15,
            "train_loss": 0.25,
            "valid_loss": 0.35,
            "train_accuracy": 0.88,
            "valid_accuracy": 0.82,
            "train_macro_f1": 0.86,
            "valid_macro_f1": 0.80,
        },
    ]

    df = build_comparison_dataframe(experiments)

    assert len(df) == 2
    assert list(df.columns) == [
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

    assert df.iloc[0]["model"] == "baseline"
    assert df.iloc[1]["model"] == "deepproblog"
    assert df.iloc[0]["valid_accuracy"] == 0.85
    assert df.iloc[1]["best_epoch"] == 15


def test_build_comparison_dataframe_empty():
    from deep_pokerlog.analysis.comparison import build_comparison_dataframe

    df = build_comparison_dataframe([])

    assert df.empty
    assert "model" in df.columns
    assert "valid_macro_f1" in df.columns


def test_aggregate_comparison():
    from deep_pokerlog.analysis.comparison import aggregate_comparison
    import pandas as pd

    df = pd.DataFrame([
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 42,
            "best_epoch": 10,
            "train_loss": 0.2,
            "valid_loss": 0.4,
            "train_accuracy": 0.8,
            "valid_accuracy": 0.7,
            "train_macro_f1": 0.75,
            "valid_macro_f1": 0.65,
        },
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 43,
            "best_epoch": 20,
            "train_loss": 0.4,
            "valid_loss": 0.6,
            "train_accuracy": 0.9,
            "valid_accuracy": 0.8,
            "train_macro_f1": 0.85,
            "valid_macro_f1": 0.75,
        },
        {
            "model": "deepproblog",
            "fraction": 0.5,
            "seed": 42,
            "best_epoch": 15,
            "train_loss": 0.3,
            "valid_loss": 0.5,
            "train_accuracy": 0.85,
            "valid_accuracy": 0.75,
            "train_macro_f1": 0.80,
            "valid_macro_f1": 0.70,
        },
    ])

    result = aggregate_comparison(df)

    assert len(result) == 2

    baseline = result[result["model"] == "baseline"].iloc[0]

    assert baseline["n_experiments"] == 2
    assert baseline["valid_loss_mean"] == 0.5
    assert baseline["valid_accuracy_mean"] == 0.75
    assert baseline["valid_macro_f1_mean"] == 0.70
    assert baseline["valid_loss_std"] > 0

    deepproblog = result[result["model"] == "deepproblog"].iloc[0]

    assert deepproblog["n_experiments"] == 1
    assert pd.isna(deepproblog["valid_loss_std"])


def test_aggregate_comparison_empty():
    from deep_pokerlog.analysis.comparison import aggregate_comparison
    import pandas as pd

    df = pd.DataFrame(columns=[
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
    ])

    result = aggregate_comparison(df)

    assert result.empty
    assert "valid_loss_mean" in result.columns
    assert "valid_loss_std" in result.columns
    assert "n_experiments" in result.columns


def test_build_paired_comparison():
    import pandas as pd
    from deep_pokerlog.analysis.comparison import build_paired_comparison

    df = pd.DataFrame([
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 42,
            "valid_loss": 0.4,
            "valid_accuracy": 0.7,
            "valid_macro_f1": 0.65,
            "best_epoch": 10,
        },
        {
            "model": "deepproblog",
            "fraction": 0.5,
            "seed": 42,
            "valid_loss": 0.3,
            "valid_accuracy": 0.8,
            "valid_macro_f1": 0.75,
            "best_epoch": 15,
        },
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 43,
            "valid_loss": 0.5,
            "valid_accuracy": 0.75,
            "valid_macro_f1": 0.70,
            "best_epoch": 12,
        },
        {
            "model": "deepproblog",
            "fraction": 1.0,
            "seed": 42,
            "valid_loss": 0.2,
            "valid_accuracy": 0.9,
            "valid_macro_f1": 0.85,
            "best_epoch": 20,
        },
    ])

    result = build_paired_comparison(df)

    assert len(result) == 1

    row = result.iloc[0]

    assert row["fraction"] == 0.5
    assert row["seed"] == 42

    assert abs(row["delta_valid_loss"] - (-0.1)) < 1e-9
    assert abs(row["delta_valid_accuracy"] - 0.1) < 1e-9
    assert abs(row["delta_valid_macro_f1"] - 0.1) < 1e-9
    assert row["delta_best_epoch"] == 5


def test_build_paired_comparison_empty():
    import pandas as pd
    from deep_pokerlog.analysis.comparison import build_paired_comparison

    df = pd.DataFrame(columns=[
        "model",
        "fraction",
        "seed",
        "valid_loss",
        "valid_accuracy",
        "valid_macro_f1",
        "best_epoch",
    ])

    result = build_paired_comparison(df)

    assert result.empty
    assert "delta_valid_loss" in result.columns
    assert "delta_valid_accuracy" in result.columns
    assert "delta_valid_macro_f1" in result.columns


def test_build_paired_comparison_unmatched_seeds():
    import pandas as pd
    from deep_pokerlog.analysis.comparison import build_paired_comparison

    df = pd.DataFrame([
        {
            "model": "baseline",
            "fraction": 0.5,
            "seed": 42,
            "valid_loss": 0.4,
            "valid_accuracy": 0.7,
            "valid_macro_f1": 0.65,
            "best_epoch": 10,
        },
        {
            "model": "deepproblog",
            "fraction": 0.5,
            "seed": 43,
            "valid_loss": 0.3,
            "valid_accuracy": 0.8,
            "valid_macro_f1": 0.75,
            "best_epoch": 15,
        },
    ])

    result = build_paired_comparison(df)

    assert result.empty


def test_analyze_paired_comparison():
    import pandas as pd
    import pytest

    from deep_pokerlog.analysis.comparison import (
        analyze_paired_comparison,
    )

    df = pd.DataFrame([
        {
            "fraction": 0.5,
            "delta_valid_loss": -0.10,
            "delta_valid_accuracy": 0.10,
            "delta_valid_macro_f1": 0.08,
        },
        {
            "fraction": 0.5,
            "delta_valid_loss": -0.20,
            "delta_valid_accuracy": 0.20,
            "delta_valid_macro_f1": 0.12,
        },
        {
            "fraction": 0.5,
            "delta_valid_loss": -0.15,
            "delta_valid_accuracy": 0.15,
            "delta_valid_macro_f1": 0.10,
        },
    ])

    result = analyze_paired_comparison(df)

    assert len(result) == 3

    loss = result[result["metric"] == "valid_loss"].iloc[0]

    assert loss["n"] == 3
    assert loss["mean_delta"] == pytest.approx(-0.15)
    assert loss["std_delta"] > 0
    assert loss["ci_lower"] < loss["mean_delta"]
    assert loss["ci_upper"] > loss["mean_delta"]
    assert loss["p_value"] < 0.05

    accuracy = result[
        result["metric"] == "valid_accuracy"
    ].iloc[0]

    assert accuracy["mean_delta"] == pytest.approx(0.15)
    assert accuracy["p_value"] < 0.05


def test_analyze_paired_comparison_single_pair():
    import pandas as pd

    from deep_pokerlog.analysis.comparison import (
        analyze_paired_comparison,
    )

    df = pd.DataFrame([
        {
            "fraction": 0.5,
            "delta_valid_loss": -0.1,
            "delta_valid_accuracy": 0.1,
            "delta_valid_macro_f1": 0.05,
        }
    ])

    result = analyze_paired_comparison(df)

    assert len(result) == 3
    assert all(result["n"] == 1)
    assert result["std_delta"].isna().all()
    assert result["p_value"].isna().all()


def test_analyze_paired_comparison_empty():
    import pandas as pd

    from deep_pokerlog.analysis.comparison import (
        analyze_paired_comparison,
    )

    df = pd.DataFrame()

    result = analyze_paired_comparison(df)

    assert result.empty
    assert "mean_delta" in result.columns
    assert "ci_lower" in result.columns
    assert "p_value" in result.columns


def test_run_comparison(tmp_path, monkeypatch):
    import pandas as pd

    import deep_pokerlog.analysis.comparison as comparison

    experiments = []

    for seed in (42, 43):
        experiments.extend([
            {
                "model": "baseline",
                "fraction": 0.5,
                "seed": seed,
                "best_epoch": 10,
                "train_loss": 0.3,
                "valid_loss": 0.4 + seed * 0.001,
                "train_accuracy": 0.85,
                "valid_accuracy": 0.80,
                "train_macro_f1": 0.82,
                "valid_macro_f1": 0.78,
            },
            {
                "model": "deepproblog",
                "fraction": 0.5,
                "seed": seed,
                "best_epoch": 15,
                "train_loss": 0.25,
                "valid_loss": 0.3 + seed * 0.001,
                "train_accuracy": 0.88,
                "valid_accuracy": 0.85,
                "train_macro_f1": 0.86,
                "valid_macro_f1": 0.83,
            },
        ])

    monkeypatch.setattr(
        comparison,
        "build_comparison",
        lambda output_dir: experiments,
    )

    result = comparison.run_comparison(tmp_path)

    comparison_dir = tmp_path / "results"

    expected_files = [
        "comparison_raw.csv",
        "comparison_aggregated.csv",
        "comparison_paired.csv",
        "comparison_statistics.csv",
    ]

    for filename in expected_files:
        assert (comparison_dir / filename).is_file()

    assert len(result["raw"]) == 4
    assert len(result["aggregated"]) == 2
    assert len(result["paired"]) == 2
    assert len(result["statistics"]) == 3

    assert result["output_dir"] == comparison_dir

    # Verify that exported CSV files can be loaded.
    loaded = pd.read_csv(
        comparison_dir / "comparison_raw.csv"
    )

    assert len(loaded) == 4


def test_generate_comparison_plots(tmp_path):
    import pandas as pd

    from deep_pokerlog.analysis.visualization import (
        generate_comparison_plots,
    )

    results_dir = tmp_path / "results"
    results_dir.mkdir()

    raw = pd.DataFrame([
        {
            "model": model,
            "fraction": 0.5,
            "seed": seed,
            "valid_loss": loss,
            "valid_accuracy": accuracy,
            "valid_macro_f1": f1,
        }
        for model, loss, accuracy, f1 in [
            ("baseline", 0.4, 0.80, 0.78),
            ("deepproblog", 0.3, 0.85, 0.83),
        ]
        for seed in (42, 43)
    ])

    aggregated = (
        raw.groupby(["model", "fraction"])
        .agg(
            valid_loss_mean=("valid_loss", "mean"),
            valid_loss_std=("valid_loss", "std"),
            valid_accuracy_mean=("valid_accuracy", "mean"),
            valid_accuracy_std=("valid_accuracy", "std"),
            valid_macro_f1_mean=("valid_macro_f1", "mean"),
            valid_macro_f1_std=("valid_macro_f1", "std"),
        )
        .reset_index()
    )

    paired = pd.DataFrame([
        {
            "fraction": 0.5,
            "seed": seed,
            "delta_valid_loss": -0.1,
            "delta_valid_accuracy": 0.05,
            "delta_valid_macro_f1": 0.05,
        }
        for seed in (42, 43)
    ])

    raw.to_csv(results_dir / "comparison_raw.csv", index=False)
    aggregated.to_csv(
        results_dir / "comparison_aggregated.csv",
        index=False,
    )
    paired.to_csv(
        results_dir / "comparison_paired.csv",
        index=False,
    )

    result = generate_comparison_plots(tmp_path)

    assert len(result) == 4

    for path in result.values():
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.suffix == ".png"
