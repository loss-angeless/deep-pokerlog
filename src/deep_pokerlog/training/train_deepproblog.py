"""Train the suit CNN through the probability of the correct game outcome."""

import torch
from problog.logic import Term
from torch.utils.data import DataLoader
from tqdm import tqdm

from deep_pokerlog.data.dataset import get_paths
from deep_pokerlog.data.pairs import CardPairDataset
from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcome_batch
from deep_pokerlog.models.suit_classifier import SuitClassifier
from deep_pokerlog.training.common import fit, validate_training_settings
from deep_pokerlog.training.epoch_metrics import EpochMetrics


def run_epoch(model, dataset, loader, device, optimizer=None, *, progress_label=None, on_batch=None):
    # loader provides batches of row indices into the CardPairDataset.
    # Pass an optimizer for training; use None for validation.
    
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    outcome_terms = [Term(outcome) for outcome in OUTCOMES]
    metrics = EpochMetrics(on_batch)
    with (
        tqdm(loader, desc=progress_label, unit="batch", ascii=True, disable=None) as batches,
        torch.set_grad_enabled(training),
    ):
        for indices in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            indices = indices.tolist()
            # Read each query's labelled outcome and map it to the common class order.
            targets = torch.tensor(
                [outcome_terms.index(dataset.to_query(index).query.args[-1]) for index in indices],
                device=device,
            )

            # Leave the outcome open so one query gives both the loss and the prediction.
            probabilities = predict_outcome_batch(model, dataset, indices, device)
            
            # Select the probability of the true outcome and compute mean negative log-likelihood.
            # Clamp near zero to keep the logarithm finite.
            p_correct = probabilities.gather(1, targets.unsqueeze(1))
            loss = -p_correct.clamp_min(1e-9).log().mean()
            metrics.update(loss, probabilities.argmax(dim=1), targets)
            
            if training:
                # Gradients flow through the solver's differentiable evaluation to the CNN.
                loss.backward()
                optimizer.step()

                
    return metrics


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
        
        # Only the classifier has trainable parameters; the game rules stay fixed.
        optimizer = torch.optim.Adam(classifier.parameters(), lr=training["learning_rate"])

        def run(training, progress_label, on_batch):
            return run_epoch(
                model, train if training else valid, train_loader if training else valid_loader,
                device, optimizer if training else None, progress_label=progress_label, on_batch=on_batch,
            )

        return classifier, run

    fit(config, device, "deepproblog", train_targets, len(valid), build_run)
