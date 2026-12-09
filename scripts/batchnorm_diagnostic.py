"""Compare checkpoint and per-pair BatchNorm statistics on validation pairs."""

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deep_pokerlog.data.dataset import file_sha256  # noqa: E402
from deep_pokerlog.data.pairs import CardPairDataset  # noqa: E402
from deep_pokerlog.game import OUTCOMES, RULES, SUITS  # noqa: E402
from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcome_batch  # noqa: E402
from deep_pokerlog.models.suit_classifier import SuitClassifier  # noqa: E402

RUN = ROOT / "outputs/comparison_v1/deepproblog/fraction_1.0/seed_69"
CHECKPOINT = RUN / "best.pt"
DEFAULT_OUTPUT = ROOT / "outputs/comparison_v1/diagnostics/batchnorm_validation_seed_69"


def outcome_probabilities(suit_x, suit_y):
    """Sum the nine independent suit combinations under the game rules."""
    # Form the 3 x 3 joint probabilities, then sum combinations for each outcome.
    joint = suit_x.unsqueeze(-1) * suit_y.unsqueeze(-2)
    return torch.stack([
        sum(joint[..., i, j] for i, x in enumerate(SUITS) for j, y in enumerate(SUITS)
            if RULES[x, y] == outcome)
        for outcome in OUTCOMES
    ], dim=-1)


def use_pair_statistics(classifier):
    """Use statistics of each two-card input without changing running buffers."""
    for module in classifier.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            # Use this pair's batch statistics without updating saved running values.
            module.train()
            module.track_running_stats = False


def pair_probabilities(classifier, row, images, cached):
    pair = torch.stack([cached[images.image_indices[row[key]]] for key in ("image_x", "image_y")])
    suits = classifier(pair).softmax(-1)
    return outcome_probabilities(suits[0], suits[1])


def check_solver(direct, exact):
    torch.testing.assert_close(direct, exact, atol=2e-6, rtol=2e-6)
    if not torch.equal(direct.argmax(-1), exact.argmax(-1)):
        raise ValueError("Exact solver and direct calculation select different outcomes")
    return (direct - exact).abs().max().item()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=3000, help="Number of validation pairs")
    parser.add_argument("--seed", type=int, default=69, help="Random seed for selecting pairs")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="Output folder (defaults to a seed-specific folder)")
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("--count and --threads must be positive")
    if args.output_dir is None:
        args.output_dir = (DEFAULT_OUTPUT if (args.seed, args.count) == (69, 3000) else
                           DEFAULT_OUTPUT.parent / f"batchnorm_validation_seed_{args.seed}_n{args.count}")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    # Load the checkpoint and verify the validation data.
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint.get("model") != "deepproblog" or tuple(checkpoint.get("outcomes", ())) != OUTCOMES:
        raise ValueError("Unexpected checkpoint model or outcome order")
    config = checkpoint["config"]
    raw_dir = ROOT / config["data"]["raw_dir"]
    pairs_dir = ROOT / config["data"]["pairs_dir"]
    pair_csv = pairs_dir / "valid_pairs.csv"
    pair_hash = file_sha256(pair_csv)
    if pair_hash != checkpoint.get("csv_sha256", {}).get("valid"):
        raise ValueError("Validation CSV does not match the checkpoint")
    dataset = CardPairDataset("valid", raw_dir, pairs_dir, config["model"]["cnn"]["input_size"])
    if args.count > len(dataset):
        raise ValueError(f"Requested {args.count} pairs, but only {len(dataset)} are available")
    # Select pairs once and cache their images for both evaluations.
    indices = sorted(random.Random(args.seed).sample(range(len(dataset)), args.count))
    rows = dataset.dataset.iloc[indices].to_dict(orient="records")
    if any(row["image_x"] == row["image_y"] for row in rows):
        raise ValueError("The direct calculation requires two distinct image sources per pair")
    images = dataset.tensor_source.dataset
    used = sorted({images.image_indices[row[key]] for row in rows for key in ("image_x", "image_y")})
    cached = {i: images[i][0].to(device) for i in used}

    classifier = SuitClassifier.from_config(config).to(device)
    classifier.load_state_dict(checkpoint["model_state_dict"])
    # Start with the running statistics stored in the checkpoint.
    classifier.eval()

    # Check the nine-combination formula against the project's exact solver.
    verify_indices = indices[:min(8, len(indices))]
    logic_model = build_deepproblog_model(config, classifier, {"valid": dataset})
    logic_model.eval()
    with torch.no_grad():
        exact = predict_outcome_batch(logic_model, dataset, verify_indices, device).cpu()
        exact_rows = dataset.dataset.iloc[verify_indices].to_dict(orient="records")
        x = torch.stack([cached[images.image_indices[r["image_x"]]] for r in exact_rows])
        y = torch.stack([cached[images.image_indices[r["image_y"]]] for r in exact_rows])
        direct = outcome_probabilities(classifier(x).softmax(-1), classifier(y).softmax(-1)).cpu()
    exact_max_diff = check_solver(direct, exact)

    # Also verify that the solver uses the two-card BatchNorm setting as intended.
    use_pair_statistics(classifier)
    with torch.no_grad():
        pair_exact = predict_outcome_batch(logic_model, dataset, verify_indices, device).cpu()
        pair_direct = torch.stack([
            pair_probabilities(classifier, row, images, cached).cpu() for row in exact_rows
        ])
    pair_exact_max_diff = check_solver(pair_direct, pair_exact)
    # Restore normal evaluation before calculating the full stored-statistics result.
    classifier.eval()
    for module in classifier.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.track_running_stats = True

    # In evaluation mode each card has fixed outputs, so cache them once.
    with torch.no_grad():
        outputs = {}
        for offset in range(0, len(used), 64):
            batch_ids = used[offset:offset + 64]
            probs = classifier(torch.stack([cached[i] for i in batch_ids])).softmax(-1).cpu()
            outputs.update(zip(batch_ids, probs))
        stored_x = torch.stack([outputs[images.image_indices[r["image_x"]]] for r in rows])
        stored_y = torch.stack([outputs[images.image_indices[r["image_y"]]] for r in rows])
        stored_predictions = outcome_probabilities(stored_x, stored_y).argmax(-1).tolist()

        use_pair_statistics(classifier)
        pair_predictions = []
        for position, row in enumerate(rows, 1):
            pair_predictions.append(int(pair_probabilities(classifier, row, images, cached).argmax().item()))
            if position % 500 == 0 or position == len(rows):
                print(f"Pair-statistics evaluation: {position}/{len(rows)}", flush=True)

    # Save the predictions and all information needed to reproduce the sample.
    targets = [OUTCOMES.index(row["outcome"]) for row in rows]
    stored_correct = sum(p == y for p, y in zip(stored_predictions, targets, strict=True))
    pair_correct = sum(p == y for p, y in zip(pair_predictions, targets, strict=True))
    summary = {
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": file_sha256(CHECKPOINT),
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_csv": pair_csv.relative_to(ROOT).as_posix(),
        "validation_csv_sha256": pair_hash,
        "sample": {"seed": args.seed, "pairs": args.count, "selection": "random.sample, sorted indices",
                   "pair_indices": indices, "distinct_images": len(used)},
        "stored_statistics": {"correct": stored_correct, "accuracy": stored_correct / args.count},
        "pair_statistics": {"correct": pair_correct, "accuracy": pair_correct / args.count},
        "accuracy_difference_points": 100 * (pair_correct - stored_correct) / args.count,
        "exact_solver_check": {"pairs": len(verify_indices), "stored_max_absolute_difference": exact_max_diff,
                               "pair_max_absolute_difference": pair_exact_max_diff},
        "runtime": {"device": str(device), "torch": str(torch.__version__), "cpu_threads": args.threads,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat()},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("pair_id", "image_x", "image_y", "true_outcome", "stored_prediction", "pair_prediction"))
        for index, row, stored, pair in zip(indices, rows, stored_predictions, pair_predictions, strict=True):
            writer.writerow((index, row["image_x"], row["image_y"], row["outcome"], OUTCOMES[stored], OUTCOMES[pair]))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Stored statistics: {stored_correct}/{args.count} = {stored_correct / args.count:.2%}")
    print(f"Pair statistics:   {pair_correct}/{args.count} = {pair_correct / args.count:.2%}")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
