"""Download the original cards and prepare reproducible, labelled pairs."""

import hashlib
import json
import random
import shutil
from pathlib import Path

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


def generate_pairs(images, dataset_dir, n_per_outcome, random_seed):
    """Generate balanced pairs, with relative paths and no duplicate examples."""
    if not isinstance(n_per_outcome, int) or isinstance(n_per_outcome, bool) or n_per_outcome <= 0:
        raise ValueError("pairs_per_outcome must be a positive integer")
    images = {suit: sorted(images[suit]) for suit in SUITS}
    rng = random.Random(random_seed)
    rows = []
    used_pairs = set()
    for outcome in OUTCOMES:
        combinations = [pair for pair, result in RULES.items() if result == outcome]
        capacity = sum(
            len(images[x]) * (len(images[x]) - 1) // 2 if x == y
            else len(images[x]) * len(images[y])
            for x, y in combinations
        )
        if n_per_outcome > capacity:
            raise ValueError(f"Requested {n_per_outcome} {outcome} pairs; only {capacity} available")
        generated = 0
        for _ in range(max(10000, n_per_outcome * 100)):
            suit_x, suit_y = rng.choice(combinations)
            if not images[suit_x] or not images[suit_y]:
                continue
            image_x = rng.choice(images[suit_x])
            image_y = rng.choice(images[suit_y])
            if image_x == image_y:
                continue
            key = tuple(sorted((image_x, image_y))) if outcome == "draw" else (image_x, image_y)
            if key in used_pairs:
                continue
            used_pairs.add(key)
            rows.append({
                "image_x": image_x.relative_to(dataset_dir).as_posix(),
                "image_y": image_y.relative_to(dataset_dir).as_posix(),
                "suit_x": suit_x,
                "suit_y": suit_y,
                "outcome": outcome,
            })
            generated += 1
            if generated == n_per_outcome:
                break
        if generated != n_per_outcome:
            raise ValueError(f"Could only generate {generated}/{n_per_outcome} pairs for {outcome}")
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def prepare_dataset(config):
    """Keep Kaggle's image splits and create pairs independently within each."""
    if set(config["data"]["splits"]) != set(SPLITS):
        raise ValueError("Expected train, valid and test split settings")
    dataset_dir, pairs_dir = get_paths(config)
    if dataset_dir.resolve() == pairs_dir.resolve() or dataset_dir.resolve() in pairs_dir.resolve().parents:
        raise ValueError("pairs_dir must be outside raw_dir")
    download_dataset(config, dataset_dir)
    split_images = {split: collect_images(dataset_dir / split) for split in SPLITS}
    fingerprint = validate_disjoint_splits(split_images)
    signature = hashlib.sha256(json.dumps({
        "version": 1,  # Bump when changing the pair-generation algorithm.
        "images": fingerprint,
        "seed": config["project"]["seed"],
        "splits": config["data"]["splits"],
        "columns": PAIR_COLUMNS,
        "rules": sorted((x, y, result) for (x, y), result in RULES.items()),
    }, sort_keys=True).encode()).hexdigest()
    if pairs_are_ready(pairs_dir, signature):
        print("Dataset already complete. Reusing existing images and pair CSVs.")
        return
    # Generate all splits before writing, so invalid settings leave no partial CSV set.
    pairs = {
        split: generate_pairs(
            split_images[split], dataset_dir,
            config["data"]["splits"][split]["pairs_per_outcome"],
            config["project"]["seed"] + offset,
        )
        for offset, split in enumerate(SPLITS)
    }
    pairs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pairs_dir / PAIRS_MANIFEST
    manifest_path.unlink(missing_ok=True)
    for split, frame in pairs.items():
        output = pairs_dir / f"{split}_pairs.csv"
        frame.to_csv(output, index=False)
        print(f"Saved {len(frame)} pairs to {output}")
    manifest_path.write_text(json.dumps({
        "signature": signature,
        "files": {split: file_sha256(pairs_dir / f"{split}_pairs.csv") for split in SPLITS},
    }), encoding="utf-8")


if __name__ == "__main__":
    prepare_dataset(load_config())
