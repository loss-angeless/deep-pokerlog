"""Load the two images and outcome label used by the neural baseline."""

from torch.utils.data import Dataset

from deep_pokerlog.data.dataset import read_pair_rows
from deep_pokerlog.data.images import load_card_images
from deep_pokerlog.game import OUTCOMES


class BaselinePairDataset(Dataset):

    def __init__(self, split, raw_dir, pairs_dir, image_size):
        # Read the split's pair CSV and the corresponding images under raw_dir.

        rows = read_pair_rows(pairs_dir, split).to_dict(orient="records")
        self.images = load_card_images(split, raw_dir, rows, image_size)
        image_indices = self.images.image_indices
        
        # Reuse image indices across pairs while keeping the player order.
        self.pairs = [
            (image_indices[row["image_x"]], image_indices[row["image_y"]]) for row in rows
        ]
        
        # Cross-entropy expects integer class indices, not outcome names.
        self.targets = [OUTCOMES.index(row["outcome"]) for row in rows]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        # Return two (3, H, W) image tensors and one integer outcome label.
        x, y = self.pairs[index]
        return self.images[x][0], self.images[y][0], self.targets[index]
