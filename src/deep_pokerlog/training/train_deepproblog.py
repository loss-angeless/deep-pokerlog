"""Train the suit CNN through the probability of the correct game outcome."""

import torch
from problog.logic import Term
from torch.utils.data import DataLoader
from tqdm import tqdm

from deep_pokerlog.data.dataset import get_paths
from deep_pokerlog.data.pairs import CardPairDataset
from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.deepproblog import build_deepproblog_model
from deep_pokerlog.models.suit_classifier import SuitClassifier
from deep_pokerlog.training.common import fit, validate_training_settings


def run_epoch(model, dataset, loader, device, optimizer=None, *, progress_label=None):
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    outcome_terms = [Term(outcome) for outcome in OUTCOMES]
    loss_sum, correct, seen = 0.0, 0, 0
    with (
        tqdm(loader, desc=progress_label, unit="batch", ascii=True, disable=None) as batches,
        torch.set_grad_enabled(training),
    ):
        for indices in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            labelled = [dataset.to_query(index) for index in indices.tolist()]
            targets = torch.tensor(
                [outcome_terms.index(query.query.args[-1]) for query in labelled], device=device,
            )
            # Leave the outcome open so one query gives both the loss and the prediction.
            queries = [query.variable_output() for query in labelled]
            results = model.solve(queries)
            probabilities = torch.stack([
                torch.stack([
                    torch.as_tensor(
                        result.result.get(query.replace_output([outcome]).query, 0.0), device=device,
                    )
                    for outcome in outcome_terms
                ])
                for query, result in zip(queries, results, strict=True)
            ])
            p_correct = probabilities.gather(1, targets.unsqueeze(1))
            loss = -p_correct.clamp_min(1e-9).log().mean()
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * targets.size(0)
            correct += (probabilities.argmax(dim=1) == targets).sum().item()
            seen += targets.size(0)
    return loss_sum / seen, correct / seen


def train_deepproblog(config, device):
    validate_training_settings(config, device)
    training = config["training"]
    batch_size = training["batch_size"]
    seed = config["project"]["seed"]
    raw_dir, pairs_dir = get_paths(config)
    image_size = config["model"]["cnn"]["input_size"]
    train = CardPairDataset("train", raw_dir, pairs_dir, image_size)
    valid = CardPairDataset("valid", raw_dir, pairs_dir, image_size)
    train_targets = train.dataset["outcome"].map(OUTCOMES.index).tolist()
    valid_loader = DataLoader(range(len(valid)), batch_size=batch_size)

    def build_run(indices):
        train_loader = DataLoader(
            indices, batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        classifier = SuitClassifier.from_config(config).to(device)
        model = build_deepproblog_model(config, classifier, {"train": train, "valid": valid})
        optimizer = torch.optim.Adam(classifier.parameters(), lr=training["learning_rate"])

        def run(training, progress_label):
            return run_epoch(
                model, train if training else valid, train_loader if training else valid_loader,
                device, optimizer if training else None, progress_label=progress_label,
            )

        return classifier, run

    fit(config, device, "deepproblog", train_targets, len(valid), build_run)
