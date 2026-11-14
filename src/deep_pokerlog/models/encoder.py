"""Common RGB encoder architecture; each model owns its own weights."""

from torch import nn

RGB_CHANNELS = 3


class CardEncoder(nn.Module):
    """Encode a batch of RGB cards as fixed-length feature vectors."""

    def __init__(self, conv_channels=(32, 64, 128), kernel_size=3):
        super().__init__()
        layers = []
        prev = RGB_CHANNELS
        for channels in conv_channels:
            layers += [
                nn.Conv2d(prev, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            prev = channels
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.layers = nn.Sequential(*layers)
        self.out_features = prev

    def forward(self, image):
        return self.layers(image)
