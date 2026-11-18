"""Shared settings, data sampling and outputs for the two trainers."""

import csv
import json
import math
import random
from time import perf_counter

import torch

from deep_pokerlog.data.dataset import PROJECT_ROOT, file_sha256, get_paths
from deep_pokerlog.game import OUTCOMES


def select_training_indices(targets, fraction, seed):
    """Sample a reproducible subset proportional to the outcome counts."""
    if not 0 < fraction <= 1 or not targets:
        raise ValueError("Training needs a nonempty dataset and a fraction in (0, 1]")
    size = max(1, round(len(targets) * fraction))
    groups = [[] for _ in OUTCOMES]
    for index, label in enumerate(targets):
        groups[label].append(index)
    quotas = [divmod(size * len(group), len(targets)) for group in groups]
    counts = [count for count, _ in quotas]
    remainder_order = sorted(range(len(groups)), key=lambda label: -quotas[label][1])
    for label in remainder_order[: size - sum(counts)]:
        counts[label] += 1

    rng = random.Random(seed)
    for group in groups:
        rng.shuffle(group)
    return sorted(index for group, count in zip(groups, counts) for index in group[:count])


def validate_training_settings(config, device):
    """Validate shared settings and apply the configured CPU thread limit."""
    training = config["training"]
    fractions = training["fractions"]
    if (
        not isinstance(fractions, list) or not fractions
        or any(type(fraction) not in (int, float) or not 0 < fraction <= 1 for fraction in fractions)
        or len(set(fractions)) != len(fractions)
    ):
        raise ValueError("training.fractions must contain distinct numbers in (0, 1]")
    epochs, batch_size = training["epochs"], training["batch_size"]
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size)):
        raise ValueError("training.epochs and training.batch_size must be positive integers")
    learning_rate = training["learning_rate"]
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("training.learning_rate must be finite and positive")
    optimizer = training["optimizer"]
    if not isinstance(optimizer, str) or optimizer.lower() != "adam":
        raise ValueError("Training currently supports optimizer: adam")
    if device.type == "cpu" and "cpu_threads" in training:
        threads = training["cpu_threads"]
        if type(threads) is not int or threads < 1:
            raise ValueError("training.cpu_threads must be a positive integer")
        torch.set_num_threads(threads)


def fit(config, device, model_name, train_targets, valid_count, build_run):
    """Train a fresh model per fraction using a model-specific epoch runner."""
    fractions = config["training"]["fractions"]
    epochs = config["training"]["epochs"]
    _, pairs_dir = get_paths(config)
    hashes = {split: file_sha256(pairs_dir / f"{split}_pairs.csv") for split in ("train", "valid")}
    seed = config["project"]["seed"]
    outputs = config["outputs"]
    experiment = outputs["experiment_name"]
    run_root = PROJECT_ROOT / outputs["dir"] / experiment / model_name

    for fraction in fractions:
        indices = select_training_indices(train_targets, fraction, seed)
        run_dir = run_root / f"fraction_{float(fraction)}" / f"seed_{seed}"
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}. Choose a new outputs.experiment_name.")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "split.json").write_text(json.dumps({
            "seed": seed, "fraction": fraction, "csv_sha256": hashes, "train_indices": indices,
        }, indent=2) + "\n", encoding="utf-8")

        torch.manual_seed(seed)
        model, run_epoch = build_run(indices)
        best_loss = math.inf
        elapsed_training = 0.0
        print(f"{model_name} {fraction:.0%} on {device}: {len(indices)} train pairs, "
              f"{valid_count} validation pairs, {epochs} epochs", flush=True)
        with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
            history = csv.writer(file)
            history.writerow(("epoch", "train_loss", "train_accuracy", "valid_loss", "valid_accuracy",
                              "train_seconds", "valid_seconds", "total_train_seconds"))
            file.flush()
            for epoch in range(1, epochs + 1):
                label = f"Epoch {epoch}/{epochs}"
                started = perf_counter()
                train_loss, train_accuracy = run_epoch(training=True, progress_label=f"{label} Train")
                train_seconds = perf_counter() - started
                elapsed_training += train_seconds
                started = perf_counter()
                valid_loss, valid_accuracy = run_epoch(training=False, progress_label=f"{label} Validation")
                valid_seconds = perf_counter() - started
                if not math.isfinite(train_loss) or not math.isfinite(valid_loss):
                    raise RuntimeError(f"Non-finite loss in {model_name} epoch {epoch}")
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    checkpoint = run_dir / "best.pt"
                    temporary = checkpoint.with_suffix(".tmp")
                    torch.save({
                        "model": model_name, "model_state_dict": model.state_dict(),
                        "config": config, "outcomes": list(OUTCOMES), "epoch": epoch,
                        "fraction": fraction, "seed": seed, "valid_loss": valid_loss,
                        "csv_sha256": hashes,
                    }, temporary)
                    temporary.replace(checkpoint)
                history.writerow((epoch, train_loss, train_accuracy, valid_loss, valid_accuracy,
                                  train_seconds, valid_seconds, elapsed_training))
                file.flush()
                print(f"{label}: train loss {train_loss:.4f}, "
                      f"train accuracy {train_accuracy:.2%}, validation loss {valid_loss:.4f}, "
                      f"validation accuracy {valid_accuracy:.2%} "
                      f"({train_seconds:.1f}s train, {valid_seconds:.1f}s validation)", flush=True)
        print(f"Best checkpoint: {run_dir / 'best.pt'}", flush=True)
