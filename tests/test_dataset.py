import shutil
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deep_pokerlog.data import dataset
from deep_pokerlog.game import OUTCOMES, RULES, SUITS
import yaml


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "kaggle-cache"
    for split_index, split in enumerate(dataset.SPLITS):
        for suit_index, suit in enumerate((*SUITS, "diamonds")):
            folder = root / split / f"ace of {suit}"
            folder.mkdir(parents=True)
            for i in range(5):
                Image.new("RGB", (20, 12), (
                    split_index * 80, suit_index * 60, i * 50
                )).save(folder / f"{i}.jpg")
        (root / split / "joker").mkdir()
        (root / split / "joker/0.jpg").write_bytes(f"{split}-joker".encode())
    (root / "cards.csv").write_text("original metadata\n", encoding="utf-8")
    return root


@pytest.fixture
def config(tmp_path):
    return {
        "project": {"seed": 69},
        "deepproblog": {"inference": "exact"},
        "model": {
            "device": "cpu",
            "cnn": {"input_size": 32, "conv_channels": [8, 16], "kernel_size": 3, "dropout": 0.25},
            "baseline": {"hidden_size": 16},
        },
        "data": {
            "kaggle_id": "test/cards",
            "raw_dir": str(tmp_path / "data/raw/cards"),
            "pairs_dir": str(tmp_path / "data/processed"),
            "pairs": {"balanced": True, "counts": dict.fromkeys(dataset.SPLITS, 12)},
        },
    }


@pytest.fixture
def downloader(monkeypatch, source):
    calls = []

    def download(kaggle_id):
        calls.append(kaggle_id)
        return str(source)

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_download=download))
    return calls


def test_fixed_class_order_and_all_rules():
    assert SUITS == ("hearts", "clubs", "spades")
    assert OUTCOMES == ("player1", "draw", "player2")
    assert RULES == {
        ("hearts", "hearts"): "draw", ("clubs", "clubs"): "draw",
        ("spades", "spades"): "draw", ("hearts", "clubs"): "player1",
        ("clubs", "spades"): "player1", ("spades", "hearts"): "player1",
        ("clubs", "hearts"): "player2", ("spades", "clubs"): "player2",
        ("hearts", "spades"): "player2",
    }


@pytest.mark.parametrize("name,expected", [
    ("ace_of_hearts", "hearts"), ("king of clubs", "clubs"),
    ("queen-of-spades", "spades"), ("ace of diamonds", None), ("joker", None),
])
def test_get_suit(name, expected):
    assert dataset.get_suit(name) == expected


def test_download_repairs_partial_copy_and_reuses_complete_copy(config, downloader):
    raw, _ = dataset.get_paths(config)
    raw.mkdir(parents=True)
    (raw / "README.txt").touch()
    dataset.download_dataset(config, raw)
    assert downloader == ["test/cards"]
    dataset.download_dataset(config, raw)
    assert len(downloader) == 1
    image = raw / "valid/ace of hearts/0.jpg"
    original = image.read_bytes()
    image.unlink()
    dataset.download_dataset(config, raw)
    assert len(downloader) == 2
    assert image.is_file()
    image.write_bytes(b"truncated")
    dataset.download_dataset(config, raw)
    assert len(downloader) == 3
    assert image.read_bytes() == original


def test_failed_copy_is_not_marked_complete(config, downloader, monkeypatch):
    raw, _ = dataset.get_paths(config)
    copytree = shutil.copytree

    def fail(*args, **kwargs):
        raise OSError("interrupted copy")

    monkeypatch.setattr(dataset.shutil, "copytree", fail)
    with pytest.raises(OSError, match="interrupted"):
        dataset.download_dataset(config, raw)
    assert not (raw / dataset.DOWNLOAD_MANIFEST).exists()
    monkeypatch.setattr(dataset.shutil, "copytree", copytree)
    dataset.download_dataset(config, raw)
    assert len(downloader) == 2


def test_pipeline_preserves_raw_data_and_generates_valid_disjoint_pairs(config, downloader, source):
    dataset.prepare_dataset(config)
    raw, output = dataset.get_paths(config)
    for original in source.rglob("*"):
        if original.is_file():
            assert (raw / original.relative_to(source)).read_bytes() == original.read_bytes()
    split_paths = []
    first_csvs = {}
    for split in dataset.SPLITS:
        csv = output / f"{split}_pairs.csv"
        first_csvs[split] = csv.read_bytes()
        frame = pd.read_csv(csv)
        assert tuple(frame.columns) == dataset.PAIR_COLUMNS
        assert frame["outcome"].value_counts().to_dict() == dict.fromkeys(OUTCOMES, 4)
        keys = []
        paths = set()
        for row in frame.to_dict("records"):
            x, y = row["image_x"], row["image_y"]
            assert x != y
            assert RULES[row["suit_x"], row["suit_y"]] == row["outcome"]
            for name, suit in [(x, row["suit_x"]), (y, row["suit_y"])]:
                assert not Path(name).is_absolute()
                assert name.startswith(split + "/")
                assert (raw / name).is_file()
                assert dataset.get_suit(Path(name).parent.name) == suit
                paths.add(name)
            keys.append((x, y))
        assert len(keys) == len(set(keys))
        split_paths.append(paths)
    assert all(not a & b for i, a in enumerate(split_paths) for b in split_paths[i + 1:])
    dataset.prepare_dataset(config)
    assert len(downloader) == 1
    assert all((output / f"{split}_pairs.csv").read_bytes() == content
               for split, content in first_csvs.items())


@pytest.mark.parametrize("balanced,count", [(True, 12), (False, 11)])
def test_reproducibility_with_different_file_order(source, balanced, count):
    images = dataset.collect_images(source / "train")
    reversed_images = {suit: list(reversed(images[suit])) for suit in reversed(SUITS)}
    assert dataset.generate_pairs(images, source, count, 42, balanced=balanced).equals(
        dataset.generate_pairs(reversed_images, source, count, 42, balanced=balanced)
    )


def test_balanced_sampling_keeps_both_draw_orders(source):
    images = dataset.collect_images(source / "train")
    images = {suit: paths[:2 if suit == "hearts" else 1] for suit, paths in images.items()}
    frame = dataset.generate_pairs(images, source, 6, 42)
    assert frame["outcome"].value_counts().to_dict() == dict.fromkeys(OUTCOMES, 2)
    a, b = (path.relative_to(source).as_posix() for path in images["hearts"])
    draws = frame[frame["outcome"] == "draw"]
    assert set(zip(draws["image_x"], draws["image_y"])) == {(a, b), (b, a)}


def test_unbalanced_sampling_can_enumerate_every_ordered_pair(source):
    images = dataset.collect_images(source / "train")
    images = {suit: paths[:size] for suit, paths, size in zip(SUITS, images.values(), [3, 2, 1])}
    expected = {
        (x.relative_to(source).as_posix(), y.relative_to(source).as_posix(), sx, sy, RULES[sx, sy])
        for sx, first in images.items() for sy, second in images.items()
        for x in first for y in second if x != y
    }
    population = dataset.generate_pairs(images, source, 30, 42, balanced=False)
    assert len(population) == 30
    assert set(population.itertuples(index=False, name=None)) == expected
    sample = dataset.generate_pairs(images, source, 5, 42, balanced=False)
    assert len(set(sample.itertuples(index=False, name=None))) == len(sample) == 5
    assert set(sample.itertuples(index=False, name=None)) <= expected


def test_content_leakage_stops_before_writing_csvs(config, downloader, source):
    shutil.copyfile(source / "train/ace of hearts/0.jpg", source / "test/ace of clubs/3.jpg")
    with pytest.raises(ValueError, match="shared between train and test"):
        dataset.prepare_dataset(config)
    assert not dataset.get_paths(config)[1].exists()


@pytest.mark.parametrize("balanced,count,maximum", [(True, 183, 180), (False, 211, 210)])
def test_impossible_pair_count_reports_maximum(source, balanced, count, maximum):
    images = dataset.collect_images(source / "train")
    with pytest.raises(ValueError, match=f"maximum is {maximum}"):
        dataset.generate_pairs(images, source, count, 42, balanced=balanced)


def test_balanced_count_requires_multiple_of_three(config, downloader):
    config["data"]["pairs"]["counts"]["train"] = 13
    with pytest.raises(ValueError, match="train balanced pair count must be a multiple of three"):
        dataset.prepare_dataset(config)
    assert not downloader


def test_missing_suit_is_rejected(source):
    for image in (source / "train/ace of hearts").iterdir():
        image.unlink()
    with pytest.raises(ValueError, match="Missing images"):
        dataset.collect_images(source / "train")


def test_main_prepares_once_then_exits_without_regenerating(config, downloader, monkeypatch, capsys):
    from deep_pokerlog import main as app

    config["project"].update(name="Test project", team="Test team")
    config["pipeline"] = {"stages": ["prepare"]}
    monkeypatch.setattr(app, "load_config", lambda: config)
    app.main()
    messages = capsys.readouterr().out
    assert "Dataset ready" in messages
    _, output = dataset.get_paths(config)
    mtimes = {path.name: path.stat().st_mtime_ns for path in output.iterdir()}

    def fail(*args, **kwargs):
        pytest.fail("Complete dataset must not be regenerated")

    monkeypatch.setattr(dataset, "generate_pairs", fail)
    app.main()
    assert "Dataset already complete" in capsys.readouterr().out
    assert len(downloader) == 1
    assert mtimes == {path.name: path.stat().st_mtime_ns for path in output.iterdir()}


def test_analysis_does_not_require_models(config, monkeypatch):
    from deep_pokerlog import main as app
    from deep_pokerlog.scripts import compare_experiments

    config["project"].update(name="Test project", team="Test team")
    config["pipeline"] = {"stages": ["analyze"]}
    calls = []
    monkeypatch.setattr(compare_experiments, "run_analysis", lambda selected: calls.append(selected))
    app.main(config)
    assert calls == [config]


@pytest.mark.parametrize("stage", ["train", "evaluate"])
def test_training_and_evaluation_require_models(config, stage):
    from deep_pokerlog import main as app

    config["pipeline"] = {"stages": [stage]}
    with pytest.raises(ValueError, match="pipeline.models"):
        app.main(config)


def test_main_trains_both_models_on_the_same_pairs(config, downloader, monkeypatch, tmp_path):
    import json

    import torch

    from deep_pokerlog import main as app
    from deep_pokerlog.models.baseline import BaselineNet
    from deep_pokerlog.models.suit_classifier import SuitClassifier

    config["project"].update(name="Test project", team="Test team")
    config["pipeline"] = {"stages": ["train"], "models": ["baseline", "deepproblog"]}
    config["training"] = {"fractions": [0.5], "epochs": 1, "batch_size": 4,
                          "learning_rate": 0.001, "optimizer": "adam"}
    config["outputs"] = {"dir": str(tmp_path / "outputs"), "experiment_name": "test"}
    dataset.prepare_dataset(config)
    _, pairs_dir = dataset.get_paths(config)
    (pairs_dir / "test_pairs.csv").unlink()
    monkeypatch.setattr(app, "load_config", lambda: config)
    monkeypatch.setattr(app, "prepare_dataset", lambda _: pytest.fail("Unexpected preparation"))
    app.main()

    splits = []
    for name, model_class, weight in (
        ("baseline", BaselineNet, "head.3.weight"),
        ("deepproblog", SuitClassifier, "head.weight"),
    ):
        run = tmp_path / "outputs/test" / name / "fraction_0.5/seed_69"
        history = pd.read_csv(run / "history.csv")
        batches = pd.read_csv(run / "batch_history.csv")
        confusion = pd.read_csv(run / "confusion.csv")
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["model"] == name and checkpoint["epoch"] == 1
        assert checkpoint["valid_loss"] == pytest.approx(history.loc[0, "valid_loss"])
        assert history.loc[0, "valid_loss"] > 0
        assert metadata["model"] == name and metadata["runtime"]["device"] == "cpu"
        assert metadata["csv_sha256"] == checkpoint["csv_sha256"]
        for split, size in (("train", 6), ("valid", 12)):
            split_batches = batches[batches["split"] == split]
            assert split_batches["pair_count"].sum() == split_batches["pairs_seen"].iloc[-1] == size
            weighted_loss = (split_batches["loss"] * split_batches["pair_count"]).sum() / size
            assert weighted_loss == pytest.approx(history.loc[0, f"{split}_loss"])
            counts = confusion[confusion["split"] == split]
            assert counts["count"].sum() == size
            correct = counts.loc[counts["actual"] == counts["predicted"], "count"].sum()
            assert correct / size == pytest.approx(history.loc[0, f"{split}_accuracy"])
            totals = counts.groupby("actual")["count"].sum() + counts.groupby("predicted")["count"].sum()
            true_positives = counts[counts["actual"] == counts["predicted"]].set_index("actual")["count"]
            assert (2 * true_positives / totals.clip(lower=1)).mean() == pytest.approx(
                history.loc[0, f"{split}_macro_f1"]
            )
        splits.append(json.loads((run / "split.json").read_text(encoding="utf-8")))
        torch.manual_seed(config["project"]["seed"])
        model = model_class.from_config(checkpoint["config"])
        assert not torch.equal(model.state_dict()[weight], checkpoint["model_state_dict"][weight])
        model.load_state_dict(checkpoint["model_state_dict"])

    assert splits[0] == splits[1]
    indices = splits[0]["train_indices"]
    assert len(indices) == len(set(indices)) == 6
    rows = dataset.read_pair_rows(pairs_dir, "train")
    assert rows.iloc[indices]["outcome"].value_counts().to_dict() == dict.fromkeys(OUTCOMES, 2)


@pytest.mark.parametrize("change", ["missing_csv", "modified_csv", "seed", "pair_count"])
def test_existing_images_reused_when_pairs_need_refresh(config, downloader, change):
    dataset.prepare_dataset(config)
    _, output = dataset.get_paths(config)
    csv = output / "valid_pairs.csv"
    original = csv.read_bytes()
    if change == "missing_csv":
        csv.unlink()
    elif change == "modified_csv":
        csv.write_bytes(b"incomplete CSV\n")
    elif change == "seed":
        config["project"]["seed"] += 1
    else:
        config["data"]["pairs"]["counts"]["valid"] = 15
    dataset.prepare_dataset(config)
    assert len(downloader) == 1
    if change in {"missing_csv", "modified_csv"}:
        assert csv.read_bytes() == original
    elif change == "seed":
        assert csv.read_bytes() != original
    else:
        assert len(pd.read_csv(csv)) == 15


def test_package_entry_point_from_another_directory(config, source, tmp_path):
    """Exercise python -m deep_pokerlog with real config loading and fake Kaggle."""
    root = tmp_path / "checkout"
    package = Path(dataset.__file__).resolve().parents[1]
    shutil.copytree(package, root / "src/deep_pokerlog", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "config").mkdir()
    config["project"].update(name="CLI project", team="CLI team")
    config["pipeline"] = {"stages": ["prepare"]}
    (root / "config/config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    stub = root / "src/kagglehub.py"
    stub.write_text(f"def dataset_download(kaggle_id):\n    return {str(source)!r}\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    missing_config = subprocess.run([sys.executable, "-m", "deep_pokerlog"], cwd=tmp_path,
                                    env=env, capture_output=True, text=True, timeout=30)
    assert missing_config.returncode != 0
    assert "select a YAML file with --config" in missing_config.stderr
    first = subprocess.run([sys.executable, "-m", "deep_pokerlog", "--config", str(root / "config/config.yaml")], cwd=tmp_path,
                           env=env, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stderr
    assert "Saved 12 pairs" in first.stdout
    assert "Dataset ready" in first.stdout
    stub.write_text("raise RuntimeError('Download must not be called again')\n", encoding="utf-8")
    config["project"]["name"] = "Alternate CLI project"
    config["pipeline"] = {"stages": ["prepare"]}
    (tmp_path / "alternate.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    second = subprocess.run([sys.executable, "-m", "deep_pokerlog", "--config", "alternate.yaml"], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=30)
    assert second.returncode == 0, second.stderr
    assert "Project: Alternate CLI project" in second.stdout
    assert "Dataset already complete" in second.stdout
    assert "DeepProbLog connected" not in second.stdout
