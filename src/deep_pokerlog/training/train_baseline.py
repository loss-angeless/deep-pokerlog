"""Train the neural baseline and save the best validation checkpoint."""

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from deep_pokerlog.data.baseline import BaselinePairDataset
from deep_pokerlog.data.dataset import get_paths
from deep_pokerlog.models.baseline import BaselineNet
from deep_pokerlog.training.common import fit, validate_training_settings
from deep_pokerlog.training.epoch_metrics import EpochMetrics


def run_epoch(model, loader, criterion, device, optimizer=None, *, progress_label=None, on_batch=None):
    # Each loader batch contains two image tensors (B, 3, H, W) and B outcome labels.
    # Pass an optimizer for training; use None for validation.
    training = optimizer is not None
    # Training enables dropout and BatchNorm updates; validation uses eval mode.
    model.train(training)
    metrics = EpochMetrics(on_batch)
    with (
        tqdm(loader, desc=progress_label, unit="batch", ascii=True, disable=None) as batches,
        # Validation needs predictions but no gradient graph.
        torch.set_grad_enabled(training),
    ):
        for x, y, targets in batches:
            x, y, targets = x.to(device), y.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x, y)
            # Cross-entropy receives raw outcome logits and integer targets.
            loss = criterion(logits, targets)
            metrics.update(loss, logits.argmax(dim=1), targets)
            if training:
                loss.backward()
                optimizer.step()
    return metrics


def train_baseline(config, device):

    # check only if the config yaml are correct
    validate_training_settings(config, device)

    training = config["training"]
    batch_size = training["batch_size"]
    seed = config["project"]["seed"]

    raw_dir, pairs_dir = get_paths(config)

    image_size = config["model"]["cnn"]["input_size"]
    train = BaselinePairDataset("train", raw_dir, pairs_dir, image_size)
    valid = BaselinePairDataset("valid", raw_dir, pairs_dir, image_size)
    
    valid_loader = DataLoader(valid, batch_size=batch_size)

    def build_run(indices):

        # Shuffle only the selected training rows with the run's seed.
        train_loader = DataLoader(
            Subset(train, indices), batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        
        model = BaselineNet.from_config(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
        criterion = nn.CrossEntropyLoss()

        def run(training, progress_label, on_batch):
            return run_epoch(
                model, train_loader if training else valid_loader, criterion, device,
                optimizer if training else None, progress_label=progress_label, on_batch=on_batch,
            )

        return model, run

    fit(config, device, "baseline", train.targets, len(valid), build_run)
