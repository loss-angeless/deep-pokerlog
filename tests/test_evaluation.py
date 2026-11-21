"""Evaluate saved checkpoints of both systems on a tiny synthetic dataset."""

import csv
import itertools
import json

import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from deep_pokerlog.data.dataset import PAIR_COLUMNS, PROJECT_ROOT, SPLITS, file_sha256, load_config
from deep_pokerlog.evaluation.evaluate import evaluate
from deep_pokerlog.evaluation.metrics import accuracy, confusion_matrix, macro_f1, summarize
from deep_pokerlog.game import OUTCOMES, RULES, SUITS
from deep_pokerlog.main import main
from deep_pokerlog.models.baseline import BaselineNet
from deep_pokerlog.models.suit_classifier import SuitClassifier


def test_metrics_match_hand_computed_values():
    targets = [0, 0, 1, 1, 2, 2]
    predicted = [0, 1, 1, 1, 0, 2]
    confusion = confusion_matrix(targets, predicted)
    assert confusion.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert accuracy(confusion) == pytest.approx(4 / 6)
    # F1 per outcome: player1 1/2, draw 4/5, player2 2/3.
    assert macro_f1(confusion) == pytest.approx((1 / 2 + 4 / 5 + 2 / 3) / 3)
    summary = summarize(targets, predicted)
    assert summary["pairs"] == 6
    assert summary["per_outcome"]["draw"] == pytest.approx(
        {"precision": 2 / 3, "recall": 1.0, "f1": 4 / 5, "support": 2}
    )


def test_metrics_reject_bad_labels():
    with pytest.raises(ValueError):
        confusion_matrix([0, 3], [0, 1])
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0])


def make_experiment(tmp_path, models=("baseline", "deepproblog"), fraction=1.0):
    config = load_config(PROJECT_ROOT / "config/example.yaml")
    raw, pairs, outputs = tmp_path / "raw", tmp_path / "pairs", tmp_path / "outputs"
    pairs.mkdir()
    config["data"].update(raw_dir=str(raw), pairs_dir=str(pairs))
    config["model"]["cnn"].update(input_size=32, conv_channels=[8, 16])
    config["model"]["device"] = "cpu"
    config["outputs"].update(dir=str(outputs), experiment_name="unit")
    config["evaluation"].update(fractions=[fraction], batch_size=4)
    config["pipeline"].update(stages=["evaluate"], models=list(models))
    for split in SPLITS:
        (raw / split).mkdir(parents=True)
        for suit, color in zip(SUITS, [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            Image.new("RGB", (32, 32), color).save(raw / split / f"{suit}.png")
        rows = [
            [f"{split}/{x}.png", f"{split}/{y}.png", x, y, RULES[x, y]]
            for x, y in itertools.product(SUITS, repeat=2)
        ]
        pd.DataFrame(rows, columns=PAIR_COLUMNS).to_csv(pairs / f"{split}_pairs.csv", index=False)

    seed = config["project"]["seed"]
    torch.manual_seed(seed)
    networks = {"baseline": BaselineNet.from_config(config), "deepproblog": SuitClassifier.from_config(config)}
    for model in models:
        run_dir = outputs / "unit" / model / f"fraction_{fraction}" / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        torch.save({
            "model": model, "model_state_dict": networks[model].state_dict(), "config": config,
            "outcomes": list(OUTCOMES), "epoch": 1, "fraction": fraction, "seed": seed,
            "valid_loss": 1.0,
            "csv_sha256": {split: file_sha256(pairs / f"{split}_pairs.csv") for split in SPLITS},
        }, run_dir / "best.pt")
    return config, outputs / "unit"


def test_evaluate_writes_predictions_metrics_and_timing(tmp_path):
    config, experiment = make_experiment(tmp_path)
    rows = evaluate(config, torch.device("cpu"), ["baseline", "deepproblog"])
    assert [row["model"] for row in rows] == ["baseline", "deepproblog"]

    for model in ("baseline", "deepproblog"):
        out = experiment / model / "fraction_1.0" / "seed_69" / "evaluation" / "test"
        with (out / "predictions.csv").open(encoding="utf-8") as file:
            predictions = list(csv.DictReader(file))
        assert len(predictions) == 9
        assert [row["pair_id"] for row in predictions] == [str(i) for i in range(9)]
        for row in predictions:
            probabilities = [float(row[f"p_{outcome}"]) for outcome in OUTCOMES]
            assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
            assert row["predicted_outcome"] == OUTCOMES[max(range(3), key=probabilities.__getitem__)]
            assert row["correct"] == str(int(row["true_outcome"] == row["predicted_outcome"]))

        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        correct = sum(row["correct"] == "1" for row in predictions)
        assert metrics["pairs"] == 9
        assert metrics["accuracy"] == pytest.approx(correct / 9)
        assert metrics["outcomes"] == list(OUTCOMES)
        timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
        assert timing["model_load_seconds"] >= 0 and timing["inference_seconds"] >= 0
        assert timing["timed_pairs"] == 9 - 4  # the first batch of four is warm-up
        assert (out / "confusion.csv").is_file()

    with (experiment / "evaluation_test.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert [row["model"] for row in summary] == ["baseline", "deepproblog"]


def test_evaluation_summary_keeps_other_models(tmp_path):
    config, experiment = make_experiment(tmp_path)
    evaluate(config, torch.device("cpu"), ["deepproblog"])
    evaluate(config, torch.device("cpu"), ["baseline"])
    with (experiment / "evaluation_test.csv").open(encoding="utf-8") as file:
        assert [row["model"] for row in csv.DictReader(file)] == ["baseline", "deepproblog"]


def test_deepproblog_matches_suit_probabilities_and_rules(tmp_path):
    """The logic model must equal summing the nine suit combinations by the rules."""
    config, experiment = make_experiment(tmp_path, models=("deepproblog",))
    evaluate(config, torch.device("cpu"), ["deepproblog"])
    run_dir = experiment / "deepproblog" / "fraction_1.0" / "seed_69"
    classifier = SuitClassifier.from_config(config)
    classifier.load_state_dict(torch.load(run_dir / "best.pt", weights_only=True)["model_state_dict"])
    classifier.eval()
    images = torch.stack([
        to_tensor(Image.open(tmp_path / "raw/test" / f"{suit}.png").convert("RGB")) for suit in SUITS
    ])
    with torch.no_grad():
        suits = classifier(images).softmax(dim=1)
    with (run_dir / "evaluation/test/predictions.csv").open(encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    for row, (x, y) in zip(predictions, itertools.product(range(3), repeat=2)):
        expected = torch.zeros(3, dtype=torch.float64)
        if x == y:
            # The same image term is one random variable: one card always draws with itself.
            # Real pair CSVs never reuse an image within a pair.
            expected[OUTCOMES.index("draw")] = 1.0
        else:
            for a, b in itertools.product(range(3), repeat=2):
                expected[OUTCOMES.index(RULES[SUITS[a], SUITS[b]])] += suits[x, a] * suits[y, b]
        actual = torch.tensor([float(row[f"p_{outcome}"]) for outcome in OUTCOMES], dtype=torch.float64)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


def test_missing_checkpoint_stops_before_writing(tmp_path):
    config, experiment = make_experiment(tmp_path, models=("baseline",))
    with pytest.raises(FileNotFoundError, match="Missing checkpoint"):
        evaluate(config, torch.device("cpu"), ["baseline", "deepproblog"])
    assert not (experiment / "baseline" / "fraction_1.0" / "seed_69" / "evaluation").exists()


def test_changed_test_csv_is_rejected(tmp_path):
    config, _ = make_experiment(tmp_path, models=("baseline",))
    csv_path = tmp_path / "pairs" / "test_pairs.csv"
    csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        evaluate(config, torch.device("cpu"), ["baseline"])


def test_main_evaluate_stage_does_not_train(tmp_path, monkeypatch):
    config, experiment = make_experiment(tmp_path, models=("baseline",))
    config["pipeline"]["models"] = ["baseline"]

    def fail(*args, **kwargs):
        raise AssertionError("evaluate must not start training")

    monkeypatch.setattr("deep_pokerlog.training.train_baseline.train_baseline", fail)
    main(config)
    assert (experiment / "evaluation_test.csv").is_file()
