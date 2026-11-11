import sys
from pathlib import Path

import pytest

# Add src to the Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deep_pokerlog.data.dataset import (
    RULES,
    generate_pairs,
    get_suit,
    is_target
)


@pytest.fixture
def fake_images(tmp_path):
    """
    Create a temporary dataset with five fake images
    for each suit.
    """

    images = {
        "hearts": [],
        "clubs": [],
        "spades": []
    }

    for suit in images:

        class_dir = tmp_path / "train" / f"ace_of_{suit}"
        class_dir.mkdir(parents=True)

        for i in range(5):

            image_path = class_dir / f"image_{i}.jpg"

            # Empty files are sufficient:
            # the pair generator only needs their paths.
            image_path.touch()

            images[suit].append(image_path)

    return tmp_path, images


def test_get_suit():

    assert get_suit("ace_of_hearts", ["hearts", "clubs", "spades"]) == "hearts"
    assert get_suit("king of clubs", ["hearts", "clubs", "spades"]) == "clubs"
    assert get_suit("queen_of_spades", ["hearts", "clubs", "spades"]) == "spades"

    assert get_suit("ace_of_diamonds", ["hearts", "clubs", "spades"]) is None


def test_is_target():

    assert is_target("ace_of_diamonds", ["diamond", "joker"])
    assert is_target("joker", ["diamond", "joker"])

    assert not is_target("ace_of_hearts", ["diamond", "joker"])


def test_pair_generation(fake_images):

    dataset_dir, images = fake_images

    df = generate_pairs(
        images=images,
        dataset_dir=dataset_dir,
        n_per_outcome=4,
        random_seed=42
    )

    # Three balanced outcomes, four examples each.
    assert len(df) == 12

    assert df["outcome"].value_counts().to_dict() == {
        "P1_WINS": 4,
        "P2_WINS": 4,
        "DRAW": 4
    }

    # Every outcome must follow the game rules.
    for _, row in df.iterrows():

        expected_outcome = RULES[
            (row["suit1"], row["suit2"])
        ]

        assert row["outcome"] == expected_outcome

    # The same physical card cannot play against itself.
    assert all(df["image1"] != df["image2"])


def test_no_duplicate_pairs(fake_images):

    dataset_dir, images = fake_images

    df = generate_pairs(
        images=images,
        dataset_dir=dataset_dir,
        n_per_outcome=4,
        random_seed=42
    )

    # Wins are ordered, while draws are unordered.
    pair_keys = []

    for _, row in df.iterrows():

        if row["outcome"] == "DRAW":

            key = tuple(sorted([
                row["image1"],
                row["image2"]
            ]))

        else:

            key = (
                row["image1"],
                row["image2"]
            )

        pair_keys.append(key)

    assert len(pair_keys) == len(set(pair_keys))


def test_reproducibility(fake_images):

    dataset_dir, images = fake_images

    df1 = generate_pairs(
        images,
        dataset_dir,
        n_per_outcome=4,
        random_seed=42
    )

    df2 = generate_pairs(
        images,
        dataset_dir,
        n_per_outcome=4,
        random_seed=42
    )

    # Same seed and same input must produce the same dataset.
    assert df1.equals(df2)


def test_relative_paths(fake_images):

    dataset_dir, images = fake_images

    df = generate_pairs(
        images,
        dataset_dir,
        n_per_outcome=4,
        random_seed=42
    )

    # Paths must not depend on the absolute location
    # of the project on the computer.
    for path in df["image1"]:
        assert not Path(path).is_absolute()

    for path in df["image2"]:
        assert not Path(path).is_absolute()
