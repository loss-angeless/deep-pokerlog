import json

import pandas as pd
import pytest

from deep_pokerlog.analysis.slide_figures import export_slide_figures


def _write_run(root, model, fraction, accuracy, ms_per_pair):
    run = root / model / f"fraction_{fraction}" / "seed_69"
    test = run / "evaluation" / "test"
    test.mkdir(parents=True)
    epochs = range(1, 4)
    pd.DataFrame({
        "epoch": list(epochs),
        "train_accuracy": [0.5, 0.7, 0.8],
        "valid_accuracy": [0.5, 0.6, 0.7],
        "valid_loss": [1.0, 0.8, 0.9],
        "train_seconds": [60.0] * 3,
        "valid_seconds": [10.0] * 3,
    }).to_csv(run / "history.csv", index=False)
    (run / "run.json").write_text(json.dumps({"train_pairs": int(30000 * fraction)}))
    (test / "metrics.json").write_text(json.dumps({
        "accuracy": accuracy,
        "confusion": [[8, 1, 1], [1, 8, 1], [1, 1, 8]],
    }))
    (test / "timing.json").write_text(json.dumps({"ms_per_pair": ms_per_pair}))


def test_export_slide_figures_writes_pdfs(tmp_path):
    results = tmp_path / "outputs"
    for fraction in (0.2, 0.5, 1.0):
        _write_run(results, "baseline", fraction, 0.8, 0.6)
        _write_run(results, "deepproblog", fraction, 0.75, 46.0)

    figures = export_slide_figures(results, tmp_path / "figures")

    assert set(figures) == {"learning", "accuracy", "cost", "confusion"}
    for path in figures.values():
        assert path.suffix == ".pdf"
        assert path.stat().st_size > 0


def test_export_slide_figures_reports_missing_evaluation(tmp_path):
    results = tmp_path / "outputs"
    _write_run(results, "baseline", 0.2, 0.8, 0.6)

    with pytest.raises(FileNotFoundError, match="deepproblog"):
        export_slide_figures(results, tmp_path / "figures", fractions=(0.2,))
