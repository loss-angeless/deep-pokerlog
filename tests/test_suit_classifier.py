"""Synthetic forward/backward checks; no downloaded data or training run."""

import pytest
import torch

from deep_pokerlog.data.dataset import PROJECT_ROOT, load_config
from deep_pokerlog.game import SUITS
from deep_pokerlog.models.baseline import BaselineNet
from deep_pokerlog.models.encoder import CardEncoder
from deep_pokerlog.models.suit_classifier import SuitClassifier


@pytest.mark.parametrize("batch_size", [1, 4])
def test_rgb_output_shape(batch_size):
    model = SuitClassifier.from_config(load_config(PROJECT_ROOT / "config/example.yaml"))
    logits = model(torch.randn(batch_size, 3, 128, 128))
    assert logits.shape == (batch_size, len(SUITS))
    assert torch.isfinite(logits).all()


def test_both_cards_backpropagate_through_one_classifier():
    torch.manual_seed(0)
    model = SuitClassifier(conv_channels=(8, 16))
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    y = torch.randn(2, 3, 32, 32, requires_grad=True)
    loss = (
        torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 1]))
        + torch.nn.functional.cross_entropy(model(y), torch.tensor([2, 0]))
    )
    loss.backward()
    for gradient in [x.grad, y.grad, model.encoder.layers[0].weight.grad, model.head.weight.grad]:
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_build_from_nondefault_config():
    config = load_config(PROJECT_ROOT / "config/example.yaml")
    config["model"]["cnn"].update(conv_channels=[8, 24], kernel_size=5, input_size=64)
    model = SuitClassifier.from_config(config).eval()
    assert model.encoder.out_features == 24
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 3)


def test_same_architecture_with_independent_model_weights():
    torch.manual_seed(0)
    baseline = BaselineNet(conv_channels=(8, 16)).eval()
    classifier = SuitClassifier(conv_channels=(8, 16))
    assert isinstance(baseline.encoder, CardEncoder)
    assert isinstance(classifier.encoder, CardEncoder)
    assert baseline.encoder is not classifier.encoder
    x, y = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        before = baseline(x, y)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=0.1)
    torch.nn.functional.cross_entropy(classifier(x), torch.tensor([0, 1])).backward()
    optimizer.step()
    with torch.no_grad():
        assert torch.equal(before, baseline(x, y))
