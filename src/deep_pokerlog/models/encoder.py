"""Common RGB encoder architecture; each model owns its own weights."""

from torch import nn

RGB_CHANNELS = 3


class CardEncoder(nn.Module):
    """Encode a batch of RGB cards as fixed-length feature vectors."""

    def __init__(self, conv_channels=(32, 64, 128), kernel_size=3):
        # conv_channels gives the output channels of each block; kernel_size sets the filter size.
        super().__init__()
        layers = []
        prev = RGB_CHANNELS
        # Default input: (B, 3, 128, 128), with B images in the batch.
        # With a 3x3 kernel, each convolution keeps height and width; max pooling halves them.
        # After the three default blocks: (B, 32, 64, 64), (B, 64, 32, 32),
        # then (B, 128, 16, 16). BatchNorm and ReLU do not change these shapes.
        for channels in conv_channels:
            layers += [
                nn.Conv2d(prev, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            prev = channels
        # Average each feature map: (B, 128, 16, 16) -> (B, 128, 1, 1).
        # Flatten removes the last two dimensions: (B, 128, 1, 1) -> (B, 128).
        # The channel count and spatial sizes depend on the configuration and input.
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        self.layers = nn.Sequential(*layers)
        self.out_features = prev

    def forward(self, image):
        # image: a batch of RGB tensors (B, 3, H, W); output: (B, out_features).
        return self.layers(image)
