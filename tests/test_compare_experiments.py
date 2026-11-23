import pandas as pd

from deep_pokerlog.scripts import compare_experiments


def test_main(monkeypatch, tmp_path, capsys):
    fake_results = {
        "aggregated": pd.DataFrame({
            "model": ["baseline"],
            "fraction": [0.5],
        }),
        "statistics": pd.DataFrame({
            "fraction": [0.5],
            "metric": ["valid_loss"],
        }),
    }

    fake_plots = {
        "performance": tmp_path / "performance.png",
        "loss_comparison": tmp_path / "loss_comparison.png",
    }

    def fake_run_comparison(output_dir):
        assert output_dir == tmp_path
        return fake_results

    def fake_generate_comparison_plots(output_dir):
        assert output_dir == tmp_path
        return fake_plots

    monkeypatch.setattr(
        compare_experiments,
        "run_comparison",
        fake_run_comparison,
    )
    monkeypatch.setattr(
        compare_experiments,
        "generate_comparison_plots",
        fake_generate_comparison_plots,
    )

    results, plots = compare_experiments.main(tmp_path)

    captured = capsys.readouterr()

    assert results is fake_results
    assert plots is fake_plots
    assert "AGGREGATED RESULTS" in captured.out
    assert "STATISTICAL ANALYSIS" in captured.out
    assert "GENERATED PLOTS" in captured.out
    assert "All results saved in:" in captured.out