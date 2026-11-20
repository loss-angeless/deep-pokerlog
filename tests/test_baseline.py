"""Sprint 1 checks for the baseline. Random tensors only, no dataset needed."""

from pathlib import Path

import pytest
import torch
import yaml

from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.baseline import BaselineNet

SIZE = 128


def load_config():
    root = Path(__file__).resolve().parents[1]
    return yaml.safe_load((root / "config" / "example.yaml").read_text(encoding="utf-8"))


def random_pair(batch_size):
    return torch.randn(batch_size, 3, SIZE, SIZE), torch.randn(batch_size, 3, SIZE, SIZE)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return BaselineNet()


def test_output_shape(model):
    image_x, image_y = random_pair(4)
    logits = model(image_x, image_y)
    assert logits.shape == (4, len(OUTCOMES))


def test_single_example_in_eval_mode(model):
    model.eval()
    with torch.no_grad():
        logits = model(*random_pair(1))
    assert logits.shape == (1, 3)


def test_gradients_reach_the_encoder(model):
    image_x, image_y = random_pair(4)
    labels = torch.tensor([0, 1, 2, 0])
    loss = torch.nn.functional.cross_entropy(model(image_x, image_y), labels)
    loss.backward()
    first_conv = model.encoder.layers[0]
    assert first_conv.weight.grad is not None
    assert first_conv.weight.grad.abs().sum() > 0


def test_swapping_the_cards_changes_the_output(model):
    model.eval()
    image_x, image_y = random_pair(2)
    with torch.no_grad():
        forward = model(image_x, image_y)
        swapped = model(image_y, image_x)
    assert not torch.allclose(forward, swapped)


def test_build_from_config():
    config = load_config()
    config["model"]["baseline"]["hidden_size"] = 37
    model = BaselineNet.from_config(config)
    cnn = config["model"]["cnn"]
    assert model.encoder.out_features == cnn["conv_channels"][-1]
    assert model.head[0].out_features == 37
    model.eval()
    size = cnn["input_size"]
    with torch.no_grad():
        logits = model(torch.randn(2, 3, size, size), torch.randn(2, 3, size, size))
    assert logits.shape == (2, 3)
