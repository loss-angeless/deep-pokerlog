"""Read pair CSVs and turn each labelled row into a DeepProbLog query."""

from pathlib import Path

import pandas as pd
from deepproblog.dataset import Dataset
from deepproblog.query import Query
from problog.logic import Constant, Term

from deep_pokerlog.data.dataset import PAIR_COLUMNS, SPLITS, get_paths
from deep_pokerlog.data.images import load_card_image_source
from deep_pokerlog.game import OUTCOMES


class CardPairDataset(Dataset):
    """Create one ground play_game/3 query for every row in a pair CSV."""

    def __init__(self, subset, raw_dir, pairs_dir, image_size=128, transform=None):
        if subset not in SPLITS:
            raise ValueError(f"Unknown split {subset!r}; expected one of {SPLITS}")

        self.key_subset = subset
        csv_path = Path(pairs_dir) / f"{subset}_pairs.csv"
        self.dataset = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if tuple(self.dataset.columns) != PAIR_COLUMNS:
            raise ValueError(
                f"Expected columns {PAIR_COLUMNS} in {csv_path}, "
                f"got {tuple(self.dataset.columns)}"
            )
        if self.dataset.empty:
            raise ValueError(f"Pair CSV is empty: {csv_path}")

        rows = self.dataset.to_dict(orient="records")
        for row in rows:
            if row["outcome"] not in OUTCOMES:
                raise ValueError(f"Invalid outcome {row['outcome']!r} in {csv_path}")

        self.tensor_source = load_card_image_source(
            subset,
            raw_dir,
            rows,
            image_size=image_size,
            transform=transform,
        )
        self.image_indices = self.tensor_source.image_indices

    def __len__(self):
        return len(self.dataset)

    def to_query(self, i: int) -> Query:
        if i < 0 or i >= len(self):
            raise IndexError(i)
        row = self.dataset.iloc[i]
        # These split-local indices address the tensor source registered for this split.
        image_x = Term(
            "tensor",
            Term(self.key_subset, Constant(self.image_indices[row["image_x"]])),
        )
        image_y = Term(
            "tensor",
            Term(self.key_subset, Constant(self.image_indices[row["image_y"]])),
        )
        # Outcomes are Prolog atoms, so represent them as Terms rather than strings.
        label = Term(row["outcome"])
        term = Term("play_game", image_x, image_y, label)
        return Query(term)


def load_pair_datasets(config, transform=None):
    """Load query datasets for train, valid and test using the project config."""
    raw_dir, pairs_dir = get_paths(config)
    image_size = config["model"]["cnn"]["input_size"]
    return {
        split: CardPairDataset(
            split,
            raw_dir,
            pairs_dir,
            image_size=image_size,
            transform=transform,
        )
        for split in SPLITS
    }
