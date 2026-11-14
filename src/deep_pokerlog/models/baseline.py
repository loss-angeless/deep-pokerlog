"""Neural baseline (Approach B): two card images -> game outcome.

The network never sees the suits or the rules. It must learn both
from the outcome label only.
"""

import torch
from torch import nn

from deep_pokerlog.game import OUTCOMES


class CardEncoder(nn.Module):
    """Small CNN that turns one card image into a feature vector.

    The same encoder can be used by the suit classifier, so that both
    approaches share the same neural part and the comparison is fair.
    """

    def __init__(self, in_channels=3, conv_channels=(32, 64, 128), kernel_size=3):
        super().__init__()
        layers = []
        prev = in_channels
        # One block per entry in conv_channels: conv -> batch norm -> relu -> pool.
        for channels in conv_channels:
            layers += [
                nn.Conv2d(prev, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            prev = channels
        # Average over the whole image, so any input size gives the same vector size.
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.layers = nn.Sequential(*layers)
        self.out_features = prev

    def forward(self, image):
        # (B, C, H, W) -> (B, out_features)
        return self.layers(image)


class BaselineNet(nn.Module):
    """Siamese CNN: one shared encoder for both cards, then a small MLP.

    Output: raw logits of shape (B, 3) in the order of OUTCOMES,
    i.e. [player1, draw, player2]. No softmax here, because
    nn.CrossEntropyLoss expects raw logits.
    """

    def __init__(
        self,
        in_channels=3,
        conv_channels=(32, 64, 128),
        kernel_size=3,
        dropout=0.25,
        hidden_size=128,
    ):
        super().__init__()
        # Shared weights: the same encoder looks at both cards.
        self.encoder = CardEncoder(in_channels, conv_channels, kernel_size)
        features = self.encoder.out_features
        # The head gets [card x, card y] side by side, so the order is kept.
        # No BatchNorm1d here: it breaks with a single example in train mode.
        self.head = nn.Sequential(
            nn.Linear(2 * features, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(OUTCOMES)),
        )

    def forward(self, image_x, image_y):
        features_x = self.encoder(image_x)
        features_y = self.encoder(image_y)
        # Concatenate (not sum or mean): the game is not symmetric,
        # so the network must know which card belongs to which player.
        both = torch.cat([features_x, features_y], dim=1)
        return self.head(both)

    @classmethod
    def from_config(cls, config):
        """Build the model from the "model.cnn" section of config.yaml."""
        cnn = config["model"]["cnn"]
        return cls(
            in_channels=cnn["input_channels"],
            conv_channels=tuple(cnn["conv_channels"]),
            kernel_size=cnn["kernel_size"],
            dropout=cnn["dropout"],
        )
