"""Single-card RGB classifier; outputs suit logits for future DeepProbLog use."""

from torch import nn

from deep_pokerlog.game import SUITS
from deep_pokerlog.models.encoder import CardEncoder


class SuitClassifier(nn.Module):
    """Return (B, 3) raw logits ordered as hearts, clubs, spades.

    Reuse this same instance for both cards within the DeepProbLog system.
    Its encoder weights are independent of the baseline's encoder weights.
    """

    def __init__(self, conv_channels=(32, 64, 128), kernel_size=3):
        super().__init__()
        self.encoder = CardEncoder(conv_channels, kernel_size)
        self.head = nn.Linear(self.encoder.out_features, len(SUITS))

    def forward(self, image):
        return self.head(self.encoder(image))

    @classmethod
    def from_config(cls, config):
        cnn = config["model"]["cnn"]
        return cls(
            conv_channels=tuple(cnn["conv_channels"]),
            kernel_size=cnn["kernel_size"],
        )
