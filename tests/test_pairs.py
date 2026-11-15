import pandas as pd
import pytest
import torch
from deepproblog.dataset import DataLoader
from PIL import Image
from problog.logic import Constant

from deep_pokerlog.data.dataset import PAIR_COLUMNS, SPLITS
from deep_pokerlog.data.pairs import CardPairDataset, load_pair_datasets


def create_pair_files(raw_dir, pairs_dir, split):
    image_x = f"{split}/ace of hearts/one.jpg"
    image_y = f"{split}/ace of clubs/two.jpg"
    for relative_path, color in [(image_x, "red"), (image_y, "blue")]:
        path = raw_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 12), color).save(path)

    pairs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "image_x": image_x,
            "image_y": image_y,
            "suit_x": "hearts",
            "suit_y": "clubs",
            "outcome": "player1",
        }],
        columns=PAIR_COLUMNS,
    ).to_csv(pairs_dir / f"{split}_pairs.csv", index=False)
    return image_x


def test_pair_csv_builds_query_and_resolves_image_tensor(tmp_path):
    raw_dir = tmp_path / "raw"
    pairs_dir = tmp_path / "pairs"
    image_x = create_pair_files(raw_dir, pairs_dir, "train")
    dataset = CardPairDataset("train", raw_dir, pairs_dir, image_size=16)

    query = dataset.to_query(0).query
    assert query.functor == "play_game"
    assert query.args[2].functor == "player1"

    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    assert batch[0].query == query

    image_term_x = query.args[0].args[0]
    image_term_y = query.args[1].args[0]
    assert image_term_x.functor == "train"
    assert image_term_y.functor == "train"
    assert image_term_x.args[0].value == dataset.image_indices[image_x]
    assert image_term_y.args[0].value == dataset.image_indices[
        "train/ace of clubs/two.jpg"
    ]

    image_index = image_term_x.args[0].value
    assert dataset.tensor_source.dataset.image_paths[image_index] == image_x
    assert dataset.tensor_source.target(image_index) == "hearts"

    tensor = dataset.tensor_source[(Constant(image_index),)]
    assert tensor.shape == (3, 16, 16)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_load_pair_datasets_uses_all_existing_splits(tmp_path):
    raw_dir = tmp_path / "raw"
    pairs_dir = tmp_path / "pairs"
    for split in SPLITS:
        create_pair_files(raw_dir, pairs_dir, split)

    datasets = load_pair_datasets({
        "data": {"raw_dir": str(raw_dir), "pairs_dir": str(pairs_dir)},
        "model": {"cnn": {"input_size": 24}},
    })

    assert tuple(datasets) == SPLITS
    assert all(len(dataset) == 1 for dataset in datasets.values())
    assert datasets["valid"].to_query(0).query.args[0].args[0].functor == "valid"
    with pytest.raises(IndexError):
        datasets["test"].to_query(1)


def test_csv_rows_reuse_indices_for_the_same_images(tmp_path):
    raw_dir = tmp_path / "raw"
    pairs_dir = tmp_path / "pairs"
    create_pair_files(raw_dir, pairs_dir, "train")
    csv_path = pairs_dir / "train_pairs.csv"
    frame = pd.read_csv(csv_path)
    reversed_pair = frame.iloc[0].copy()
    reversed_pair["image_x"], reversed_pair["image_y"] = (
        reversed_pair["image_y"],
        reversed_pair["image_x"],
    )
    reversed_pair["suit_x"], reversed_pair["suit_y"] = "clubs", "hearts"
    reversed_pair["outcome"] = "player2"
    pd.concat([frame, reversed_pair.to_frame().T], ignore_index=True).to_csv(
        csv_path, index=False
    )

    dataset = CardPairDataset("train", raw_dir, pairs_dir, image_size=16)
    first_query = dataset.to_query(0).query
    second_query = dataset.to_query(1).query

    first_indices = [term.args[0].args[0].value for term in first_query.args[:2]]
    second_indices = [term.args[0].args[0].value for term in second_query.args[:2]]
    assert first_query.functor == "play_game"
    assert second_query.functor == "play_game"
    assert second_indices == first_indices[::-1]
    assert len(dataset.tensor_source) == 2
    assert dataset.tensor_source.dataset[0][1] == "clubs"
    assert second_query.args[2].functor == "player2"


def test_pair_dataset_rejects_paths_from_another_split(tmp_path):
    raw_dir = tmp_path / "raw"
    pairs_dir = tmp_path / "pairs"
    image_x = create_pair_files(raw_dir, pairs_dir, "valid")
    frame = pd.read_csv(pairs_dir / "valid_pairs.csv")
    frame.loc[0, "image_x"] = image_x.replace("valid/", "train/", 1)
    frame.to_csv(pairs_dir / "valid_pairs.csv", index=False)

    with pytest.raises(ValueError, match="relative valid image path"):
        CardPairDataset("valid", raw_dir, pairs_dir)
