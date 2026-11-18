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
            "splits": {split: {"pairs_per_outcome": 4} for split in dataset.SPLITS},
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
            keys.append(tuple(sorted((x, y))) if row["outcome"] == "draw" else (x, y))
        assert len(keys) == len(set(keys))
        split_paths.append(paths)
    assert all(not a & b for i, a in enumerate(split_paths) for b in split_paths[i + 1:])
    dataset.prepare_dataset(config)
    assert len(downloader) == 1
    assert all((output / f"{split}_pairs.csv").read_bytes() == content
               for split, content in first_csvs.items())


def test_reproducibility_with_different_file_order(source):
    images = dataset.collect_images(source / "train")
    reversed_images = {suit: list(reversed(paths)) for suit, paths in images.items()}
    assert dataset.generate_pairs(images, source, 4, 42).equals(
        dataset.generate_pairs(reversed_images, source, 4, 42)
    )


def test_content_leakage_stops_before_writing_csvs(config, downloader, source):
    shutil.copyfile(source / "train/ace of hearts/0.jpg", source / "test/ace of clubs/3.jpg")
    with pytest.raises(ValueError, match="shared between train and test"):
        dataset.prepare_dataset(config)
    assert not dataset.get_paths(config)[1].exists()


def test_impossible_pair_count_fails_immediately(source):
    images = dataset.collect_images(source / "train")
    with pytest.raises(ValueError, match="only 30 available"):
        dataset.generate_pairs(images, source, 31, 42)


def test_missing_suit_is_rejected(source):
    for image in (source / "train/ace of hearts").iterdir():
        image.unlink()
    with pytest.raises(ValueError, match="Missing images"):
        dataset.collect_images(source / "train")


def test_main_prepares_once_then_exits_without_regenerating(config, downloader, monkeypatch, capsys):
    from deep_pokerlog import main as app

    config["project"].update(name="Test project", team="Test team")
    monkeypatch.setattr(app, "load_config", lambda: config)
    app.main()
    messages = capsys.readouterr().out
    assert "Dataset ready" in messages
    assert "Baseline initialized" in messages
    assert "Suit classifier initialized" in messages
    assert "DeepProbLog connected: P(player1)=" in messages
    _, output = dataset.get_paths(config)
    mtimes = {path.name: path.stat().st_mtime_ns for path in output.iterdir()}

    def fail(*args, **kwargs):
        pytest.fail("Complete dataset must not be regenerated")

    monkeypatch.setattr(dataset, "generate_pairs", fail)
    app.main()
    assert "Dataset already complete" in capsys.readouterr().out
    assert len(downloader) == 1
    assert mtimes == {path.name: path.stat().st_mtime_ns for path in output.iterdir()}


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
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["model"] == name and checkpoint["epoch"] == 1
        assert checkpoint["valid_loss"] == pytest.approx(history.loc[0, "valid_loss"])
        assert history.loc[0, "valid_loss"] > 0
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
        config["data"]["splits"]["valid"]["pairs_per_outcome"] = 5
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
    (root / "config/config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    stub = root / "src/kagglehub.py"
    stub.write_text(f"def dataset_download(kaggle_id):\n    return {str(source)!r}\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    first = subprocess.run([sys.executable, "-m", "deep_pokerlog"], cwd=tmp_path,
                           env=env, capture_output=True, text=True, timeout=30)
    assert first.returncode == 0, first.stderr
    assert "Saved 12 pairs" in first.stdout
    assert "Dataset ready" in first.stdout
    assert "Baseline initialized" in first.stdout
    assert "Suit classifier initialized" in first.stdout
    assert "DeepProbLog connected: P(player1)=" in first.stdout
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
