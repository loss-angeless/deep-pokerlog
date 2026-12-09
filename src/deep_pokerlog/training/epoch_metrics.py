"""Collect comparable training and validation metrics for either model."""

import math

import torch

from deep_pokerlog.game import OUTCOMES


class EpochMetrics:
    def __init__(self, on_batch=None):
        self.on_batch = on_batch
        self.confusion = torch.zeros((len(OUTCOMES), len(OUTCOMES)), dtype=torch.long)
        self.loss_sum = 0.0
        self.pairs_seen = 0
        self.batch = 0

    def update(self, loss, predicted, targets):
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise RuntimeError(f"Non-finite loss in batch {self.batch + 1}")
        pair_count = targets.numel()
        classes = len(OUTCOMES)
        # Flatten (true class, predicted class) into one index for bincount.
        cells = (targets * classes + predicted).cpu()
        counts = torch.bincount(cells, minlength=classes ** 2).reshape(classes, classes)
        self.confusion += counts
        # Weight batch means by their sizes, including a smaller final batch.
        self.loss_sum += batch_loss * pair_count
        self.pairs_seen += pair_count
        self.batch += 1
        if self.on_batch is not None:
            accuracy = counts.diag().sum().item() / pair_count
            self.on_batch(self.batch, pair_count, self.pairs_seen, batch_loss, accuracy)

    @property
    def loss(self):
        return self.loss_sum / self.pairs_seen

    @property
    def accuracy(self):
        return self.confusion.diag().sum().item() / self.pairs_seen

    @property
    def macro_f1(self):
        # A class with no true or predicted examples contributes zero.
        totals = self.confusion.sum(dim=0) + self.confusion.sum(dim=1)
        return (2 * self.confusion.diag() / totals.clamp_min(1)).mean().item()
