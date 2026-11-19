"""Connect the shared suit classifier, image sources and exact game inference."""

from pathlib import Path

import torch
from deepproblog.engines import ExactEngine
from deepproblog.model import Model
from deepproblog.network import Network
from deepproblog.query import Query
from problog.logic import Term
from torch import nn

from deep_pokerlog.game import OUTCOMES

LOGIC_PATH = Path(__file__).resolve().parents[1] / "logic" / "CardGame.pl"


class SuitProbabilities(nn.Module):
    """Keep the classifier's logits API and normalize only at the logic boundary."""

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, images):
        # Tensor sources load on CPU; follow the classifier's configured device.
        device = next(self.classifier.parameters()).device
        return self.classifier(images.to(device)).softmax(dim=-1)


def build_deepproblog_model(config, classifier, datasets):
    """Use the same classifier instance for both cards and all split sources."""
    if config["deepproblog"]["inference"] != "exact":
        raise ValueError("Only exact DeepProbLog inference is supported")
    network = Network(SuitProbabilities(classifier), "suit_net", batching=True)
    model = Model(LOGIC_PATH, [network])
    model.set_engine(ExactEngine(model))
    for split, dataset in datasets.items():
        model.add_tensor_source(split, dataset.tensor_source)
    return model


def predict_outcomes(model, dataset, index=0):
    """Return differentiable probabilities ordered as player1, draw, player2.

    All outcomes are queried independently of the row's target label. Callers
    control train/eval mode and whether gradients are required.
    """
    image_x, image_y, _ = dataset.to_query(index).query.args
    queries = [
        Query(Term("play_game", image_x, image_y, Term(outcome)))
        for outcome in OUTCOMES
    ]
    results = model.solve(queries)
    return torch.stack([
        torch.as_tensor(result.result[query.query])
        for query, result in zip(queries, results)
    ])
