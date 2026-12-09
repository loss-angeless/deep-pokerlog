"""Test-set metrics shared by both systems, in the fixed OUTCOMES order."""

import torch

from deep_pokerlog.game import OUTCOMES


def confusion_matrix(targets, predicted, classes=len(OUTCOMES)):
    """Return counts with actual outcomes as rows and predictions as columns."""
    # Inputs are equally sized sequences of integer labels from 0 to classes - 1.
    targets = torch.as_tensor(targets, dtype=torch.long).flatten().cpu()
    predicted = torch.as_tensor(predicted, dtype=torch.long).flatten().cpu()
    if targets.shape != predicted.shape:
        raise ValueError("targets and predicted must have the same number of pairs")
    if targets.numel() and (
        min(targets.min(), predicted.min()) < 0 or max(targets.max(), predicted.max()) >= classes
    ):
        raise ValueError(f"Labels must be integers in [0, {classes})")
    # Count each (actual, predicted) pair using one flattened matrix index.
    cells = targets * classes + predicted
    return torch.bincount(cells, minlength=classes ** 2).reshape(classes, classes)


def accuracy(confusion):
    total = confusion.sum().item()
    if total == 0:
        raise ValueError("Cannot compute accuracy without pairs")
    return confusion.diag().sum().item() / total


def per_class_scores(confusion):
    """Precision, recall and F1 per outcome; an empty class scores zero."""
    confusion = confusion.double()
    correct = confusion.diag()
    predicted = confusion.sum(dim=0)
    actual = confusion.sum(dim=1)
    # Clamp empty denominators so classes with no examples receive zero.
    precision = correct / predicted.clamp_min(1)
    recall = correct / actual.clamp_min(1)
    f1 = 2 * correct / (predicted + actual).clamp_min(1)
    return {
        outcome: {
            "precision": precision[i].item(), "recall": recall[i].item(),
            "f1": f1[i].item(), "support": int(actual[i].item()),
        }
        for i, outcome in enumerate(OUTCOMES)
    }


def macro_f1(confusion):
    """Unweighted mean of the per-outcome F1 scores."""
    scores = per_class_scores(confusion)
    return sum(score["f1"] for score in scores.values()) / len(scores)


def summarize(targets, predicted):
    """Collect the comparison metrics for one model on one split."""
    confusion = confusion_matrix(targets, predicted)
    return {
        "pairs": int(confusion.sum().item()),
        "accuracy": accuracy(confusion),
        "macro_f1": macro_f1(confusion),
        "per_outcome": per_class_scores(confusion),
        "confusion": confusion.tolist(),
    }
