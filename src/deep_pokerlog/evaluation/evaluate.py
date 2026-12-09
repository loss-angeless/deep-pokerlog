"""Score saved checkpoints of both systems on the same split and time them.

For every selected model and training fraction this stage loads ``best.pt``,
rebuilds the model (for DeepProbLog also the logic program and the image
source), predicts every pair with ``eval()`` and gradients disabled, and writes:

``<run_dir>/evaluation/<split>/``
    ``predictions.csv``  one row per pair with the three outcome probabilities
    ``metrics.json``     accuracy, macro-F1, per-outcome scores and confusion
    ``confusion.csv``    actual versus predicted counts
    ``timing.json``      model loading and inference times, kept apart

``<outputs.dir>/<experiment>/evaluation_<split>.csv`` collects one summary row
per evaluated run so the analysis stage can read a single file.
"""

import csv
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from deep_pokerlog.data.dataset import PROJECT_ROOT, SPLITS, file_sha256, get_paths
from deep_pokerlog.evaluation.metrics import summarize
from deep_pokerlog.game import OUTCOMES

MODELS = ("baseline", "deepproblog")
SUMMARY_COLUMNS = (
    "model", "fraction", "seed", "split", "checkpoint_epoch", "pairs", "accuracy", "macro_f1",
    "model_load_seconds", "inference_seconds", "ms_per_pair", "pairs_per_second", "device",
)


def evaluation_settings(config):
    """Read the evaluation block, falling back to the training settings."""

    evaluation = config.get("evaluation") or {}
    training = config.get("training") or {}
    split = evaluation.get("split", "test")

    if split not in SPLITS:
        raise ValueError(f"evaluation.split must be one of {SPLITS}")
    
    batch_size = evaluation.get("batch_size", training.get("batch_size", 32))

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("evaluation.batch_size must be a positive integer")
    
    fractions = evaluation.get("fractions", training.get("fractions"))
    if (
        not isinstance(fractions, list) or not fractions
        or any(type(f) not in (int, float) or not 0 < f <= 1 for f in fractions)
        or len(set(fractions)) != len(fractions)
    ):
        raise ValueError("evaluation.fractions must contain distinct numbers in (0, 1]")
    
    warmup = evaluation.get("warmup_batches", 1)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("evaluation.warmup_batches must be a non-negative integer")
    
    threads = evaluation.get("cpu_threads", training.get("cpu_threads"))
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("evaluation.cpu_threads must be a positive integer")
    
    return {
        "split": split, "batch_size": batch_size, "fractions": fractions,
        "save_predictions": bool(evaluation.get("save_predictions", True)),
        "warmup_batches": warmup, "cpu_threads": threads,
    }


def run_directory(config, model_name, fraction):
    outputs = config["outputs"]
    return (
        PROJECT_ROOT / outputs["dir"] / outputs["experiment_name"] / model_name
        / f"fraction_{float(fraction)}" / f"seed_{config['project']['seed']}"
    )


def find_checkpoints(config, models, fractions):
    """Locate every checkpoint first, so a missing one stops before any work."""
    
    checkpoints = {
        (model, fraction): run_directory(config, model, fraction) / "best.pt"
        for model in models for fraction in fractions
    }

    missing = [path for path in checkpoints.values() if not path.is_file()]

    if missing:
        listed = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing checkpoint(s):\n  {listed}\n"
            "Run the train stage for these models and fractions, or check "
            "outputs.experiment_name, project.seed and evaluation.fractions."
        )
    
    return checkpoints


class CachedImages:
    """Decode each distinct card once so inference timing excludes disk access."""

    def __init__(self, images):
        self.items = [images[index] for index in range(len(images))]
        self.image_indices = images.image_indices

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[int(index)]


def synchronize(device):
    if device.type == "cuda":
        # Wait for queued GPU work so elapsed wall time includes its execution.
        torch.cuda.synchronize(device)


def load_checkpoint(path, model_name, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("model") != model_name:
        raise ValueError(f"{path} holds a {checkpoint.get('model')!r} checkpoint, expected {model_name!r}")
    if tuple(checkpoint.get("outcomes", ())) != OUTCOMES:
        raise ValueError(f"{path} uses outcome order {checkpoint.get('outcomes')}, expected {OUTCOMES}")
    return checkpoint


def check_split_hash(checkpoint, csv_path, split, path):
    """Refuse to score a checkpoint on a different CSV than the one it was trained with."""
    expected = checkpoint.get("csv_sha256", {}).get(split)
    if expected is None:
        print(f"Warning: {path} does not record a {split} CSV hash; cannot confirm the same pairs.")
        return None
    actual = file_sha256(csv_path)
    if actual != expected:
        raise ValueError(
            f"{csv_path} differs from the {split} CSV used during training of {path}. "
            "Regenerate the pairs with the same data settings and seed."
        )
    return actual


def build_baseline(checkpoint, config, split, device):
    from deep_pokerlog.data.baseline import BaselinePairDataset
    from deep_pokerlog.models.baseline import BaselineNet

    raw_dir, pairs_dir = get_paths(config)
    image_size = checkpoint["config"]["model"]["cnn"]["input_size"]
    dataset = BaselinePairDataset(split, raw_dir, pairs_dir, image_size)
    dataset.images = CachedImages(dataset.images)

    def load_model():
        model = BaselineNet.from_config(checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        return model.to(device).eval()

    def predict(model, indices):
        x = torch.stack([dataset[index][0] for index in indices]).to(device)
        y = torch.stack([dataset[index][1] for index in indices]).to(device)
        return model(x, y).softmax(dim=1)

    return dataset.targets, load_model, predict


def build_deepproblog(checkpoint, config, split, device):
    from deep_pokerlog.data.pairs import CardPairDataset
    from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcome_batch
    from deep_pokerlog.models.suit_classifier import SuitClassifier

    raw_dir, pairs_dir = get_paths(config)
    image_size = checkpoint["config"]["model"]["cnn"]["input_size"]
    dataset = CardPairDataset(split, raw_dir, pairs_dir, image_size)
    dataset.tensor_source.dataset = CachedImages(dataset.tensor_source.dataset)
    targets = dataset.dataset["outcome"].map(OUTCOMES.index).tolist()

    def load_model():
        classifier = SuitClassifier.from_config(checkpoint["config"])
        classifier.load_state_dict(checkpoint["model_state_dict"])
        classifier.to(device)
        # The CNN weights alone do not run the game rules: rebuild the logic model too.
        model = build_deepproblog_model(checkpoint["config"], classifier, {split: dataset})
        model.eval()
        return model

    def predict(model, indices):
        return predict_outcome_batch(model, dataset, indices, device)

    return targets, load_model, predict


BUILDERS = {"baseline": build_baseline, "deepproblog": build_deepproblog}


def evaluate_run(config, device, settings, model_name, fraction, checkpoint_path):
    
    split = settings["split"]
    _, pairs_dir = get_paths(config)
    csv_path = pairs_dir / f"{split}_pairs.csv"

    started = perf_counter()
    checkpoint = load_checkpoint(checkpoint_path, model_name, device)
    csv_hash = check_split_hash(checkpoint, csv_path, split, checkpoint_path)
    targets, load_model, predict = BUILDERS[model_name](checkpoint, config, split, device)
    data_seconds = perf_counter() - started

    synchronize(device)
    started = perf_counter()
    model = load_model()
    synchronize(device)
    load_seconds = perf_counter() - started

    # Keep batch indices in dataset order so predictions match the CSV rows.
    batches = list(DataLoader(range(len(targets)), batch_size=settings["batch_size"]))
    probabilities = [None] * len(batches)
    
    with torch.no_grad():
        # Keep warm-up predictions for metrics, but exclude their time from timing.
        warmup = min(settings["warmup_batches"], len(batches))
        
        for i in range(warmup):
            probabilities[i] = predict(model, batches[i].tolist()).cpu()
        
        # Synchronize before and after timing because GPU operations can be asynchronous.
        synchronize(device)
        started = perf_counter()
        for i in range(warmup, len(batches)):
            probabilities[i] = predict(model, batches[i].tolist()).cpu()
        synchronize(device)
        
        inference_seconds = perf_counter() - started
    
    # Metrics use every pair, including the warm-up pairs.
    probabilities = torch.cat(probabilities).double()
    predicted = probabilities.argmax(dim=1)
    metrics = summarize(targets, predicted)

    timed_pairs = sum(len(batch) for batch in batches[warmup:])
    timing = {
        "device": str(device), "batch_size": settings["batch_size"],
        "data_setup_seconds": data_seconds,
        "model_load_seconds": load_seconds,
        "warmup_batches": warmup, "timed_pairs": timed_pairs,
        "inference_seconds": inference_seconds,
        "ms_per_pair": 1000 * inference_seconds / timed_pairs if timed_pairs else None,
        "pairs_per_second": timed_pairs / inference_seconds if inference_seconds > 0 else None,
        "notes": (
            "Images are decoded into memory during data setup, so inference excludes disk access. "
            "model_load_seconds covers building the network, loading weights and, for DeepProbLog, "
            "the logic program. Warm-up batches are predicted but not timed."
        ),
    }

    runtime = {
        "platform": platform.platform(), "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(), "python": platform.python_version(),
        "torch": str(torch.__version__),
    }

    if device.type == "cuda":
        runtime.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    
    if model_name == "deepproblog":
        runtime["deepproblog"] = version("deepproblog")

    out_dir = checkpoint_path.parent / "evaluation" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    
    context = {
        "model": model_name, "fraction": fraction, "seed": checkpoint["seed"], "split": split,
        "checkpoint": (
            checkpoint_path.relative_to(PROJECT_ROOT).as_posix()
            if checkpoint_path.is_relative_to(PROJECT_ROOT) else str(checkpoint_path)
        ),
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_valid_loss": checkpoint["valid_loss"],
        "csv_sha256": csv_hash, "outcomes": list(OUTCOMES),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime,
    }
    
    write_json(out_dir / "metrics.json", {**context, **metrics})
    write_json(out_dir / "timing.json", {**context, **timing})
    
    with (out_dir / "confusion.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("actual", "predicted", "count"))
        writer.writerows(
            (actual, OUTCOMES[j], metrics["confusion"][i][j])
            for i, actual in enumerate(OUTCOMES) for j in range(len(OUTCOMES))
        )
    
    if settings["save_predictions"]:
        write_predictions(out_dir / "predictions.csv", csv_path, targets, predicted, probabilities)

    print(f"{model_name} {fraction:.0%} on {split}: accuracy {metrics['accuracy']:.2%}, "
          f"macro-F1 {metrics['macro_f1']:.4f}, load {load_seconds:.2f}s, "
          f"inference {inference_seconds:.2f}s ({timing['ms_per_pair'] or 0:.3f} ms/pair)", flush=True)
    
    
    return {
        "model": model_name, "fraction": float(fraction), "seed": checkpoint["seed"], "split": split,
        "checkpoint_epoch": checkpoint["epoch"], "pairs": metrics["pairs"],
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "model_load_seconds": load_seconds, "inference_seconds": inference_seconds,
        "ms_per_pair": timing["ms_per_pair"], "pairs_per_second": timing["pairs_per_second"],
        "device": str(device),
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_predictions(path, csv_path, targets, predicted, probabilities):
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("pair_id", "image_x", "image_y", "true_outcome", "predicted_outcome",
                         *(f"p_{outcome}" for outcome in OUTCOMES), "correct"))
        for pair_id, (row, target, guess, probs) in enumerate(
            zip(rows, targets, predicted.tolist(), probabilities.tolist(), strict=True)
        ):
            writer.writerow((pair_id, row["image_x"], row["image_y"], OUTCOMES[target],
                             OUTCOMES[guess], *probs, int(target == guess)))


def write_summary(config, split, rows):
    """Merge new rows into the experiment summary, replacing reruns of the same run."""
    outputs = config["outputs"]
    path = PROJECT_ROOT / outputs["dir"] / outputs["experiment_name"] / f"evaluation_{split}.csv"
    key = lambda row: (row["model"], float(row["fraction"]), int(row["seed"]))  # noqa: E731
    merged = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as file:
            merged = {key(row): row for row in csv.DictReader(file)}
    # A rerun replaces only the matching model, fraction and seed.
    merged.update({key(row): row for row in rows})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged[k] for k in sorted(merged))
    return path


def evaluate(config, device, models):
    """Entry point of the evaluate stage; never trains or changes checkpoints."""
    
    if not models or any(model not in MODELS for model in models):
        raise ValueError(f"pipeline.models must list models from {MODELS}")
    
    settings = evaluation_settings(config)

    if device.type == "cpu" and settings["cpu_threads"] is not None:
        torch.set_num_threads(settings["cpu_threads"])

    checkpoints = find_checkpoints(config, models, settings["fractions"])
    rows = []

    for (model, fraction), path in checkpoints.items():
        rows.append(evaluate_run(config, device, settings, model, fraction, path))
        
        # Write after every run so a crash later keeps the finished results.
        summary = write_summary(config, settings["split"], rows[-1:])
    
    
    print(f"Evaluation summary: {summary}", flush=True)
    return rows
