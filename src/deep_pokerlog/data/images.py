"""Image loading and tensor-source mapping for card-pair CSV splits."""

from collections.abc import Iterator, Mapping
from pathlib import Path

import torch
from PIL import Image
from problog.logic import Constant
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, ToTensor

from deep_pokerlog.game import SUITS


def _relative_image_path(value: str, split: str) -> Path:
    path = Path(value)
    # Only paths inside the requested split are valid pair-CSV entries.
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or path.parts[0] != split
    ):
        raise ValueError(f"Expected a relative {split} image path, got {value!r}")
    
    return path


class CardImageDataset(Dataset):
    """Image and suit-label tuples indexed by the paths in a pair CSV."""

    def __init__(self, raw_dir, split, image_paths, suit_labels, transform):
        self.raw_dir = Path(raw_dir).resolve()
        self.split = split
        self.image_paths = tuple(image_paths)
        self.image_indices = {
            image_path: index for index, image_path in enumerate(self.image_paths)
        }
        self.suit_labels = tuple(suit_labels)
        self.transform = transform

    def __getitem__(self, index):
        # index identifies one image; return its tensor and suit label.
        # The default transform produces (3, image_size, image_size), usually (3, 128, 128).
        index = int(index)
        value = self.image_paths[index]
        image_path = (self.raw_dir / _relative_image_path(value, self.split)).resolve()
        
        try:
            image_path.relative_to(self.raw_dir)
        except ValueError as error:
            raise ValueError(
                f"Image path escapes the dataset directory: {value!r}"
            ) from error

        # Convert every source image to RGB before resizing and tensor conversion.
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.suit_labels[index]

    def __len__(self):
        return len(self.image_paths)


class CardImageSource(Mapping[tuple[Constant, ...], torch.Tensor]):
    """Resolve DeepProbLog image terms through a split's indexed dataset."""

    def __init__(self, subset, datasets):
        self.subset = subset
        self.dataset = datasets[self.subset]

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[tuple[Constant, ...]]:
        # DeepProbLog looks up a tensor source by the argument tuple of its Term.
        return iter(((Constant(index),) for index in range(len(self.dataset))))

    def __getitem__(self, item) -> torch.Tensor:
        index = int(item[0])
        # The suit label is metadata; the neural predicate receives only pixels.
        return self.dataset[index][0]

    def target(self, index: int):
        return self.dataset[index][1]

    @property
    def image_indices(self):
        return self.dataset.image_indices


def load_card_images(
    subset, raw_dir, rows, image_size=128, transform=None
) -> CardImageDataset:
    """Build the indexed image dataset from a split's pair rows."""

    # rows contains pair dictionaries with image_x, image_y, suit_x and suit_y.
    # subset identifies the split; raw_dir contains the split image folders.
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
        raise ValueError("image_size must be a positive integer")

    # Deduplicate images used in multiple pairs and check their suit labels agree.
    suit_by_path = {}
    for row in rows:

        if row["suit_x"] not in SUITS or row["suit_y"] not in SUITS:
            raise ValueError(f"Invalid suit labels in the {subset} pair data")
        
        for image_column, suit_column in (
            ("image_x", "suit_x"),
            ("image_y", "suit_y"),
        ):
            
            image_path = row[image_column]
            _relative_image_path(image_path, subset)

            suit = row[suit_column]
            if image_path in suit_by_path and suit_by_path[image_path] != suit:
                raise ValueError(
                    f"Image {image_path!r} has conflicting suit labels "
                    f"in the {subset} pair data"
                )
            
            suit_by_path[image_path] = suit

    raw_dir = Path(raw_dir).resolve()

    # One stable, split-local index lets different pairs reuse the same card.
    image_paths = tuple(sorted(suit_by_path))

    for value in image_paths:
        full_path = (raw_dir / _relative_image_path(value, subset)).resolve()
        
        try:
            full_path.relative_to(raw_dir)
        except ValueError as error:
            raise ValueError(
                f"Image path escapes the dataset directory: {value!r}"
            ) from error
        
        if not full_path.is_file():
            raise FileNotFoundError(
                f"Image referenced by the {subset} pair data does not exist: {full_path}"
            )

    # Resize first so images from the CSV can be batched into equal-sized tensors.
    image_transform = (
        transform
        if transform is not None
        else Compose([Resize((image_size, image_size)), ToTensor()])
    )
    return CardImageDataset(
        raw_dir, subset, image_paths, [suit_by_path[path] for path in image_paths], image_transform
    )


def load_card_image_source(subset, raw_dir, rows, image_size=128, transform=None):
    """Expose a split's image dataset as a DeepProbLog tensor source."""
    images = load_card_images(subset, raw_dir, rows, image_size, transform)
    return CardImageSource(subset, {subset: images})
