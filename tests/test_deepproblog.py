"""Exercise the real CSV -> pixels -> neural predicate -> exact solver path."""

import itertools

import pandas as pd
import pytest
import torch
from PIL import Image

from deep_pokerlog.data.dataset import PAIR_COLUMNS, PROJECT_ROOT, SPLITS, load_config
from deep_pokerlog.data.pairs import load_pair_datasets
from deep_pokerlog.game import OUTCOMES, RULES, SUITS
from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcomes
from deep_pokerlog.models.suit_classifier import SuitClassifier


def make_datasets(tmp_path):
    config = load_config(PROJECT_ROOT / "config/example.yaml")
    raw = tmp_path / "raw"
    pairs = tmp_path / "pairs"
    pairs.mkdir()
    config["data"].update(raw_dir=str(raw), pairs_dir=str(pairs))
    config["model"]["cnn"].update(input_size=32, conv_channels=[8, 16])
    for split in SPLITS:
        (raw / split).mkdir(parents=True)
        for suit, color in zip(SUITS, [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            Image.new("RGB", (32, 32), color).save(raw / split / f"{suit}.png")
        rows = [
            [f"{split}/{x}.png", f"{split}/{y}.png", x, y, RULES[x, y]]
            for x, y in itertools.product(SUITS, repeat=2)
        ]
        pd.DataFrame(rows, columns=PAIR_COLUMNS).to_csv(pairs / f"{split}_pairs.csv", index=False)
    return config, load_pair_datasets(config)


class ColorLogits(torch.nn.Module):
    """Known suit predictions let the solver's outcomes be checked exactly."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(60.0))

    def forward(self, images):
        return images.mean(dim=(-2, -1)) * self.scale


def test_neural_predicate_resolves_all_splits_and_nine_outcomes(tmp_path):
    config, datasets = make_datasets(tmp_path)
    model = build_deepproblog_model(config, ColorLogits(), datasets)
    model.eval()
    with torch.no_grad():
        for dataset in datasets.values():
            for index, (x, y) in enumerate(itertools.product(SUITS, repeat=2)):
                probabilities = predict_outcomes(model, dataset, index)
                expected = torch.tensor([float(outcome == RULES[x, y]) for outcome in OUTCOMES])
                torch.testing.assert_close(probabilities, expected, atol=1e-6, rtol=0)


def test_real_classifier_receives_gradients_through_game_inference(tmp_path):
    torch.manual_seed(69)
    config, datasets = make_datasets(tmp_path)
    classifier = SuitClassifier.from_config(config)
    model = build_deepproblog_model(config, classifier, datasets)
    assert model.networks["suit_net"].network_module.classifier is classifier
    model.train()
    # Row 1 contains two different cards; its label is never an inference input.
    probabilities = predict_outcomes(model, datasets["train"], 1)
    assert probabilities.shape == (3,)
    assert torch.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    (-probabilities[OUTCOMES.index("player1")].log()).backward()
    for gradient in [classifier.head.weight.grad, classifier.encoder.layers[0].weight.grad]:
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_unsupported_inference_is_rejected():
    with pytest.raises(ValueError, match="Only exact"):
        build_deepproblog_model({"deepproblog": {"inference": "approximate"}}, None, {})
