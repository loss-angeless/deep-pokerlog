"""Shared settings, data sampling and outputs for the two trainers."""

import csv
import json
import math
import platform
import random
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import torch

from deep_pokerlog.data.dataset import PROJECT_ROOT, file_sha256, get_paths
from deep_pokerlog.game import OUTCOMES


def select_training_indices(targets, fraction, seed):
    """Sample a reproducible subset proportional to the outcome counts."""
    # targets contains integer outcome indices in OUTCOMES order, one per pair.
    # fraction is in (0, 1]; seed controls the selection.
    if not 0 < fraction <= 1 or not targets:
        raise ValueError("Training needs a nonempty dataset and a fraction in (0, 1]")
    size = max(1, round(len(targets) * fraction))
    # Split the available row indices by outcome before selecting a fraction.
    groups = [[] for _ in OUTCOMES]
    for index, label in enumerate(targets):
        groups[label].append(index)
    # Allocate proportional counts; give leftover places to the largest remainders.
    quotas = [divmod(size * len(group), len(targets)) for group in groups]
    counts = [count for count, _ in quotas]
    remainder_order = sorted(range(len(groups)), key=lambda label: -quotas[label][1])
    for label in remainder_order[: size - sum(counts)]:
        counts[label] += 1

    # The same seed and labels give both models the same training subset.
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


def measure_epoch(run_epoch, epoch, label, split, batch_log):
    
    def on_batch(batch, pair_count, pairs_seen, loss, accuracy):
        batch_log.writerow((epoch, split, batch, pair_count, pairs_seen, loss, accuracy))

    phase = "Train" if split == "train" else "Validation"
    
    started = perf_counter()
    stats = run_epoch(training=(split == "train"), progress_label=f"{label} {phase}", on_batch=on_batch)
    return stats, perf_counter() - started


def fit(config, device, model_name, train_targets, valid_count, build_run):
    """Train a fresh model per fraction using a model-specific epoch runner."""

    fractions = config["training"]["fractions"]
    epochs = config["training"]["epochs"]

    _, pairs_dir = get_paths(config)
    # Save dataset hashes so later evaluation can check it uses the same pairs.
    hashes = {split: file_sha256(pairs_dir / f"{split}_pairs.csv") for split in ("train", "valid")}
    test_csv = pairs_dir / "test_pairs.csv"
    
    if test_csv.is_file():
        hashes["test"] = file_sha256(test_csv)

    seed = config["project"]["seed"]
    outputs = config["outputs"]
    experiment = outputs["experiment_name"]

    run_root = PROJECT_ROOT / outputs["dir"] / experiment / model_name
    
    runtime = {
        "device": str(device), "platform": platform.platform(), "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(), "python": platform.python_version(),
        "torch": str(torch.__version__), "torchvision": version("torchvision"),
    }

    if device.type == "cuda":
        runtime.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    
    if model_name == "deepproblog":
        runtime["deepproblog"] = version("deepproblog")

    for fraction in fractions:
        
        indices = select_training_indices(train_targets, fraction, seed)
        
        run_dir = run_root / f"fraction_{float(fraction)}" / f"seed_{seed}"
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}. Choose a new outputs.experiment_name.")
       
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "split.json").write_text(json.dumps({
            "seed": seed, "fraction": fraction, "csv_sha256": hashes, "train_indices": indices,
        }, indent=2) + "\n", encoding="utf-8")

        # Start a fresh model for each fraction with reproducible initialization.
        torch.manual_seed(seed)
        
        model, run_epoch = build_run(indices)
        
        (run_dir / "run.json").write_text(json.dumps({
            "model": model_name, "experiment": experiment, "fraction": fraction, "seed": seed,
            "train_pairs": len(indices), "valid_pairs": valid_count, "outcomes": list(OUTCOMES),
            "epochs": epochs, "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_selection": "min_valid_loss", "csv_sha256": hashes,
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime, "config": config,
        }, indent=2) + "\n", encoding="utf-8")
        
        best_loss = math.inf
        elapsed_training = 0.0
        
        print(f"{model_name} {fraction:.0%} on {device}: {len(indices)} train pairs, "
              f"{valid_count} validation pairs, {epochs} epochs", flush=True)
        with (
            (run_dir / "history.csv").open("w", encoding="utf-8", newline="", buffering=1) as epochs_file,
            (run_dir / "batch_history.csv").open("w", encoding="utf-8", newline="", buffering=1) as batches_file,
            (run_dir / "confusion.csv").open("w", encoding="utf-8", newline="", buffering=1) as confusion_file,
        ):
            history = csv.writer(epochs_file)
            batches = csv.writer(batches_file)
            confusion = csv.writer(confusion_file)
            history.writerow(("epoch", "train_loss", "train_accuracy", "valid_loss", "valid_accuracy",
                              "train_seconds", "valid_seconds", "total_train_seconds", "train_macro_f1",
                              "valid_macro_f1", "train_pairs", "valid_pairs", "is_new_best"))
            batches.writerow(("epoch", "split", "batch", "pair_count", "pairs_seen", "loss", "accuracy"))
            confusion.writerow(("epoch", "split", "actual", "predicted", "count"))
            
            for epoch in range(1, epochs + 1):
                
                label = f"Epoch {epoch}/{epochs}"
                train, train_seconds = measure_epoch(run_epoch, epoch, label, "train", batches)
                valid, valid_seconds = measure_epoch(run_epoch, epoch, label, "valid", batches)
                
                elapsed_training += train_seconds
                # Choose the checkpoint by validation loss, not by test results.
                is_new_best = valid.loss < best_loss
                
                if is_new_best:
                    best_loss = valid.loss
                    checkpoint = run_dir / "best.pt"
                    # Replace the checkpoint only after the new file is fully written.
                    temporary = checkpoint.with_suffix(".tmp")
                    torch.save({
                        "model": model_name, "model_state_dict": model.state_dict(),
                        "config": config, "outcomes": list(OUTCOMES), "epoch": epoch,
                        "fraction": fraction, "seed": seed, "valid_loss": valid.loss,
                        "csv_sha256": hashes,
                    }, temporary)
                    temporary.replace(checkpoint)
                
                for split, stats in (("train", train), ("valid", valid)):
                    confusion.writerows(
                        (epoch, split, true_label, predicted_label, stats.confusion[i, j].item())
                        for i, true_label in enumerate(OUTCOMES)
                        for j, predicted_label in enumerate(OUTCOMES)
                    )
                
                history.writerow((epoch, train.loss, train.accuracy, valid.loss, valid.accuracy,
                                  train_seconds, valid_seconds, elapsed_training, train.macro_f1,
                                  valid.macro_f1, train.pairs_seen, valid.pairs_seen, is_new_best))
                
                print(f"{label}: train loss {train.loss:.4f}, "
                      f"train accuracy {train.accuracy:.2%}, validation loss {valid.loss:.4f}, "
                      f"validation accuracy {valid.accuracy:.2%}, macro-F1 {valid.macro_f1:.4f} "
                      f"({train_seconds:.1f}s train, {valid_seconds:.1f}s validation)", flush=True)
        
        
        print(f"Best checkpoint: {run_dir / 'best.pt'}", flush=True)
