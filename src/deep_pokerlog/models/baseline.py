"""Neural baseline (Approach B): two card images -> game outcome.

The network never sees the suits or the rules. It must learn both
from the outcome label only.
"""

import torch
from torch import nn

from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.encoder import CardEncoder


class BaselineNet(nn.Module):
    """Siamese CNN: one shared encoder for both cards, then a small MLP.

    Output: raw logits of shape (B, 3) in the order of OUTCOMES,
    i.e. [player1, draw, player2]. No softmax here, because
    nn.CrossEntropyLoss expects raw logits.
    """

    def __init__(
        self,
        conv_channels=(32, 64, 128),
        kernel_size=3,
        dropout=0.25,
        hidden_size=128,
    ):
        super().__init__()
        # Shared weights: the same encoder looks at both cards.
        self.encoder = CardEncoder(conv_channels, kernel_size)
        features = self.encoder.out_features
        # The head gets [card x, card y] side by side, so the order is kept.
        # Default shapes: (B, 256) -> (B, 128) -> (B, 3) outcome logits.
        # No BatchNorm1d here: it breaks with a single example in train mode.
        self.head = nn.Sequential(
            nn.Linear(2 * features, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(OUTCOMES)),
        )

    def forward(self, image_x, image_y):
        # Both inputs have shape (B, 3, H, W), with matching rows for each pair.
        # The shared encoder returns (B, features) for each card.
        features_x = self.encoder(image_x)
        features_y = self.encoder(image_y)
        # Concatenate (not sum or mean): the game is not symmetric,
        # so the network must know which card belongs to which player.
        # Concatenation gives (B, 2 * features), or (B, 256) with default settings.
        both = torch.cat([features_x, features_y], dim=1)
        return self.head(both)

    @classmethod
    def from_config(cls, config):
        """Read the common CNN settings and the baseline-specific head size."""
        cnn = config["model"]["cnn"]
        return cls(
            conv_channels=tuple(cnn["conv_channels"]),
            kernel_size=cnn["kernel_size"],
            dropout=cnn["dropout"],
            hidden_size=config["model"]["baseline"]["hidden_size"],
        )
