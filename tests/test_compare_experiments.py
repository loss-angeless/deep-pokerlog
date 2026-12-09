import pandas as pd

from deep_pokerlog.analysis import comparison, slide_figures, visualization
from deep_pokerlog.scripts import compare_experiments


def test_run_analysis_exports_configured_slide_figures(monkeypatch, tmp_path, capsys):
    output_dir = tmp_path / "outputs" / "experiment"
    figures_dir = tmp_path / "figures"
    calls = []

    def fake_comparison(path):
        calls.append(("comparison", path))
        return {"output_dir": path, "aggregated": pd.DataFrame(), "statistics": pd.DataFrame()}

    def fake_plots(path):
        calls.append(("plots", path))
        return {"performance": path / "performance.png"}

    def fake_export(path, destination, *, fractions, seed):
        calls.append(("slides", path, destination, fractions, seed))
        return {"accuracy": destination / "accuracy.pdf"}

    monkeypatch.setattr(compare_experiments, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(comparison, "run_comparison", fake_comparison)
    monkeypatch.setattr(visualization, "generate_comparison_plots", fake_plots)
    monkeypatch.setattr(slide_figures, "export_slide_figures", fake_export)
    compare_experiments.run_analysis({
        "outputs": {"dir": "outputs", "experiment_name": "experiment"},
        "analysis": {"slide_figures_dir": "figures"},
        "training": {"fractions": [0.2, 1.0]},
        "project": {"seed": 69},
    })

    assert calls == [
        ("comparison", output_dir),
        ("plots", output_dir),
        ("slides", output_dir, figures_dir, [0.2, 1.0], 69),
    ]
    assert "SLIDE FIGURES" in capsys.readouterr().out
