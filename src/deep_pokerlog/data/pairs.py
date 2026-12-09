"""Read pair CSVs and turn each labelled row into a DeepProbLog query."""

from deepproblog.dataset import Dataset
from deepproblog.query import Query
from problog.logic import Constant, Term

from deep_pokerlog.data.dataset import SPLITS, get_paths, read_pair_rows
from deep_pokerlog.data.images import load_card_image_source


class CardPairDataset(Dataset):
    """Create one ground play_game/3 query for every row in a pair CSV."""

    def __init__(self, subset, raw_dir, pairs_dir, image_size=128, transform=None):
        # subset is train, valid or test; pairs_dir contains that split's pair CSV.
        # raw_dir contains the images referenced by the CSV.
        self.key_subset = subset
        self.dataset = read_pair_rows(pairs_dir, subset)
        rows = self.dataset.to_dict(orient="records")

        # DeepProbLog resolves query image indices through this split-specific source.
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
        # i is a row index; return play_game(image_x, image_y, outcome).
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
        # The target label is part of the training query; prediction can leave it open.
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
