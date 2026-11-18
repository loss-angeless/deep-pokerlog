"""Download the original cards and prepare reproducible, labelled pairs."""

import hashlib
import json
import random
import shutil
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from deep_pokerlog.game import OUTCOMES, RULES, SUITS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DOWNLOAD_MANIFEST = ".download_manifest.json"
PAIRS_MANIFEST = ".pairs_manifest.json"
PAIR_COLUMNS = ("image_x", "image_y", "suit_x", "suit_y", "outcome")


def load_config(path=PROJECT_ROOT / "config/config.yaml"):
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_paths(config):
    return (
        PROJECT_ROOT / config["data"]["raw_dir"],
        PROJECT_ROOT / config["data"]["pairs_dir"],
    )


def read_pair_rows(pairs_dir, split):
    """Read and validate a prepared pair CSV for either model."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    csv_path = Path(pairs_dir) / f"{split}_pairs.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing pair CSV: {csv_path}. Run the prepare stage first.")
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != PAIR_COLUMNS:
        raise ValueError(f"Expected columns {PAIR_COLUMNS} in {csv_path}, got {tuple(frame.columns)}")
    if frame.empty:
        raise ValueError(f"Pair CSV is empty: {csv_path}")
    invalid = frame.loc[~frame["outcome"].isin(OUTCOMES), "outcome"]
    if not invalid.empty:
        raise ValueError(f"Invalid outcome {invalid.iloc[0]!r} in {csv_path}")
    return frame


def get_suit(class_name):
    tokens = class_name.lower().replace("_", " ").replace("-", " ").split()
    return next((suit for suit in SUITS if suit in tokens), None)


def collect_images(split_dir):
    """Select supported suits without changing the original files."""
    images = {suit: [] for suit in SUITS}
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        suit = get_suit(class_dir.name)
        if suit is not None:
            images[suit].extend(
                path for path in sorted(class_dir.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
    if any(not paths for paths in images.values()):
        raise ValueError(f"Missing images for one or more suits in {split_dir}")
    return images


def download_dataset(config, dataset_dir):
    """Reuse a complete local copy; repair incomplete copies from KaggleHub."""
    kaggle_id = config["data"]["kaggle_id"]
    manifest_path = dataset_dir / DOWNLOAD_MANIFEST
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest["kaggle_id"] == kaggle_id
                and manifest["files"]
                and all((dataset_dir / name).is_file()
                        and (dataset_dir / name).stat().st_size == size
                        for name, size in manifest["files"].items())
            ):
                return
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    import kagglehub

    source = Path(kagglehub.dataset_download(kaggle_id))
    for split in SPLITS:
        collect_images(source / split)
    files = {
        path.relative_to(source).as_posix(): path.stat().st_size
        for path in sorted(source.rglob("*")) if path.is_file()
    }
    dataset_dir.mkdir(parents=True, exist_ok=True)
    # An interrupted copy must never be considered complete on the next run.
    manifest_path.unlink(missing_ok=True)
    shutil.copytree(source, dataset_dir, dirs_exist_ok=True)
    manifest_path.write_text(
        json.dumps({"kaggle_id": kaggle_id, "files": files}), encoding="utf-8"
    )


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_disjoint_splits(split_images):
    """Reject shared files or byte-identical images across the original splits."""
    owners = {}
    fingerprint = hashlib.sha256()
    for split, images in split_images.items():
        for paths in images.values():
            for path in paths:
                digest = file_sha256(path)
                if digest in owners and owners[digest] != split:
                    raise ValueError(
                        f"Image shared between {owners[digest]} and {split}: {path}"
                    )
                owners[digest] = split
                fingerprint.update(json.dumps([split, path.as_posix(), digest]).encode())
    return fingerprint.hexdigest()


def pairs_are_ready(pairs_dir, signature):
    """Accept only unchanged CSVs prepared with the same images and settings."""
    try:
        manifest = json.loads((pairs_dir / PAIRS_MANIFEST).read_text(encoding="utf-8"))
        return manifest["signature"] == signature and all(
            file_sha256(pairs_dir / f"{split}_pairs.csv") == manifest["files"][split]
            for split in SPLITS
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pair_blocks(images):
    """Group the index ranges for ordered pairs by outcome."""
    blocks = {outcome: [] for outcome in OUTCOMES}
    for x in SUITS:
        for y in SUITS:
            size = len(images[x]) * max(0, len(images[y]) - (x == y))
            if size:
                blocks[RULES[x, y]].append((x, y, size))
    return blocks


def pair_capacity(blocks):
    return {outcome: sum(size for _, _, size in blocks[outcome]) for outcome in OUTCOMES}


def sample_pair_rows(images, blocks, count, rng):
    ends = list(accumulate(size for _, _, size in blocks))
    total = ends[-1] if ends else 0
    for index in rng.sample(range(total), count):
        block_index = bisect_right(ends, index)
        start = ends[block_index - 1] if block_index else 0
        x, y, _ = blocks[block_index]
        first, second = divmod(index - start, len(images[y]) - (x == y))
        # Equal-suit blocks omit the diagonal and include both orders.
        if x == y and second >= first:
            second += 1
        yield images[x][first], images[y][second], x, y, RULES[x, y]


def generate_pairs(images, dataset_dir, count, random_seed, *, balanced=True):
    """Sample unique ordered pairs uniformly within each outcome or globally."""
    if type(count) is not int or count <= 0:
        raise ValueError("Pair count must be a positive integer")
    if type(balanced) is not bool:
        raise ValueError("data.pairs.balanced must be true or false")
    if balanced and count % len(OUTCOMES):
        raise ValueError("Balanced pair count must be a multiple of three")

    blocks = pair_blocks(images)
    capacities = pair_capacity(blocks)
    available = len(OUTCOMES) * min(capacities.values()) if balanced else sum(capacities.values())
    if count > available:
        mode = "balanced" if balanced else "unbalanced"
        by_outcome = ", ".join(f"{outcome}={size}" for outcome, size in capacities.items())
        raise ValueError(f"Requested {count} {mode} pairs, maximum is {available} ({by_outcome})")

    images = {
        suit: [path.relative_to(dataset_dir).as_posix() for path in sorted(images[suit])]
        for suit in SUITS
    }
    rng = random.Random(random_seed)
    if balanced:
        rows = [row for outcome in OUTCOMES
                for row in sample_pair_rows(images, blocks[outcome], count // len(OUTCOMES), rng)]
    else:
        all_blocks = [block for outcome in OUTCOMES for block in blocks[outcome]]
        rows = list(sample_pair_rows(images, all_blocks, count, rng))
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def pair_settings(data):
    if "pairs" in data:
        counts = data["pairs"]["counts"]
        balanced = data["pairs"]["balanced"]
    else:
        # Older configurations express balanced counts per outcome.
        legacy_splits = data["splits"]
        counts = {split: settings["pairs_per_outcome"] for split, settings in legacy_splits.items()}
        if any(type(count) is not int for count in counts.values()):
            raise ValueError("pairs_per_outcome must be a positive integer")
        counts = {split: count * len(OUTCOMES) for split, count in counts.items()}
        balanced = True

    if not isinstance(counts, dict) or set(counts) != set(SPLITS):
        raise ValueError("data.pairs.counts must contain train, valid and test")
    if type(balanced) is not bool:
        raise ValueError("data.pairs.balanced must be true or false")
    for split, count in counts.items():
        if type(count) is not int or count <= 0:
            raise ValueError(f"{split} pair count must be a positive integer")
        if balanced and count % len(OUTCOMES):
            raise ValueError(f"{split} balanced pair count must be a multiple of three")
    return counts, balanced


def print_pair_summary(split, images, outcomes):
    image_counts = ", ".join(f"{suit}={len(images[suit])}" for suit in SUITS)
    capacities = pair_capacity(pair_blocks(images))
    possible = ", ".join(f"{outcome}={capacities[outcome]}" for outcome in OUTCOMES)
    generated = outcomes.value_counts()
    distribution = ", ".join(f"{outcome}={generated.get(outcome, 0)}" for outcome in OUTCOMES)
    print(f"{split}: images ({image_counts}), possible pairs {sum(capacities.values())} "
          f"({possible}), generated pairs {len(outcomes)} ({distribution})")


def prepare_dataset(config):
    """Keep Kaggle's image splits and create pairs independently within each."""
    counts, balanced = pair_settings(config["data"])
    dataset_dir, pairs_dir = get_paths(config)
    if dataset_dir.resolve() == pairs_dir.resolve() or dataset_dir.resolve() in pairs_dir.resolve().parents:
        raise ValueError("pairs_dir must be outside raw_dir")
    download_dataset(config, dataset_dir)
    split_images = {split: collect_images(dataset_dir / split) for split in SPLITS}
    fingerprint = validate_disjoint_splits(split_images)
    signature = hashlib.sha256(json.dumps({
        "version": 2,  # Bump when changing the pair-generation algorithm.
        "images": fingerprint,
        "seed": config["project"]["seed"],
        "pairs": {"counts": counts, "balanced": balanced},
        "columns": PAIR_COLUMNS,
        "rules": sorted((x, y, result) for (x, y), result in RULES.items()),
    }, sort_keys=True).encode()).hexdigest()
    if pairs_are_ready(pairs_dir, signature):
        print("Dataset already complete. Reusing existing images and pair CSVs.")
        for split in SPLITS:
            print_pair_summary(split, split_images[split], read_pair_rows(pairs_dir, split)["outcome"])
        return
    # Generate all splits before writing, so invalid settings leave no partial CSV set.
    pairs = {}
    for offset, split in enumerate(SPLITS):
        try:
            pairs[split] = generate_pairs(
                split_images[split], dataset_dir, counts[split],
                config["project"]["seed"] + offset, balanced=balanced,
            )
        except ValueError as error:
            raise ValueError(f"{split}: {error}") from error
    pairs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pairs_dir / PAIRS_MANIFEST
    with TemporaryDirectory(dir=pairs_dir) as temp:
        pending = Path(temp)
        files = {}
        for split, frame in pairs.items():
            output = pending / f"{split}_pairs.csv"
            frame.to_csv(output, index=False)
            files[split] = file_sha256(output)
        pending_manifest = pending / PAIRS_MANIFEST
        pending_manifest.write_text(json.dumps({"signature": signature, "files": files}), encoding="utf-8")
        manifest_path.unlink(missing_ok=True)
        for split, frame in pairs.items():
            output = pairs_dir / f"{split}_pairs.csv"
            (pending / output.name).replace(output)
            print(f"Saved {len(frame)} pairs to {output}")
            print_pair_summary(split, split_images[split], frame["outcome"])
        pending_manifest.replace(manifest_path)


if __name__ == "__main__":
    prepare_dataset(load_config())
