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
    # Treat spaces, underscores and hyphens as word separators.
    tokens = class_name.lower().replace("_", " ").replace("-", " ").split()
    # Return the first supported suit in the name, or None if there is none.
    return next((suit for suit in SUITS if suit in tokens), None)


def collect_images(split_dir):
    """Select supported suits without changing the original files."""
    # split_dir is a Path such as data/raw/cards/train, containing class folders.

    # Create an empty list for each supported suit.
    images = {suit: [] for suit in SUITS}

    # Visit each class folder in a stable order.
    for class_dir in sorted(split_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        # Find the suit in the folder name and skip unsupported suits.
        suit = get_suit(class_dir.name)
        if suit is not None:
            # Add image paths from this folder and its subfolders.
            images[suit].extend(
                path for path in sorted(class_dir.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )

    # Every supported suit must have at least one image.
    if any(not paths for paths in images.values()):
        raise ValueError(f"Missing images for one or more suits in {split_dir}")
    
    return images


def download_dataset(config, dataset_dir):
    """Reuse a complete local copy; repair incomplete copies from KaggleHub."""
    # config contains data.kaggle_id; dataset_dir is the project's raw data folder.
    
    kaggle_id = config["data"]["kaggle_id"]

    # Reuse the local copy if its manifest matches the requested dataset.
    manifest_path = dataset_dir / DOWNLOAD_MANIFEST

    if manifest_path.is_file():
        try:

            # The manifest stores each file's relative path and size.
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
            # A missing or invalid manifest means the local copy must be repaired.
            pass

    # Import KaggleHub only when the local copy needs to be downloaded or repaired.
    import kagglehub

    # KaggleHub returns a local path, downloading to its cache if necessary.
    source = Path(kagglehub.dataset_download(kaggle_id))

    # Check that every split has images for each supported suit before copying.
    for split in SPLITS:
        collect_images(source / split)

    # Record relative paths and sizes to check the copied files on future runs.
    files = {
        path.relative_to(source).as_posix(): path.stat().st_size
        for path in sorted(source.rglob("*")) if path.is_file()
    }

    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Remove the old manifest first, so an interrupted copy is not marked complete.
    manifest_path.unlink(missing_ok=True)

    # Copy from the KaggleHub cache to the project's data folder.
    shutil.copytree(source, dataset_dir, dirs_exist_ok=True)

    # Write the manifest only after the copy succeeds.
    manifest_path.write_text(
        json.dumps({"kaggle_id": kaggle_id, "files": files}), encoding="utf-8"
    )


def file_sha256(path):
    # Hash file contents so changes can be detected even when filenames stay the same.
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_disjoint_splits(split_images):
    """Reject shared files or byte-identical images across the original splits."""
    # split_images maps each split to suit names and their lists of image Paths.
    # Record the split that first used each image's content hash.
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
                # Combine split, path and contents into one fingerprint of the images.
                fingerprint.update(json.dumps([split, path.as_posix(), digest]).encode())
    
    return fingerprint.hexdigest()


def pairs_are_ready(pairs_dir, signature):
    """Accept only unchanged CSVs prepared with the same images and settings."""
    try:
        manifest = json.loads((pairs_dir / PAIRS_MANIFEST).read_text(encoding="utf-8"))
        # Check both the preparation settings and the contents of every CSV.
        return manifest["signature"] == signature and all(
            file_sha256(pairs_dir / f"{split}_pairs.csv") == manifest["files"][split]
            for split in SPLITS
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pair_blocks(images):
    """Group the index ranges for ordered pairs by outcome."""
    # images maps each suit to the list of images available in one split.
    blocks = {outcome: [] for outcome in OUTCOMES}
    # Each block represents all ordered pairs for one combination of suits.
    for x in SUITS:
        for y in SUITS:
            # For equal suits, exclude pairing an image with itself.
            size = len(images[x]) * max(0, len(images[y]) - (x == y))
            if size:
                # The game rules decide which outcome this entire block belongs to.
                blocks[RULES[x, y]].append((x, y, size))
    return blocks


def pair_capacity(blocks):
    return {outcome: sum(size for _, _, size in blocks[outcome]) for outcome in OUTCOMES}


def sample_pair_rows(images, blocks, count, rng):
    # images maps suits to paths; blocks contains (first suit, second suit, size).
    # count is the number of unique ordered pairs; rng is a seeded random generator.
    # Cumulative block sizes map each possible pair to one integer index.
    ends = list(accumulate(size for _, _, size in blocks))
    total = ends[-1] if ends else 0
    # Sample distinct indices without building a list of every possible pair.
    for index in rng.sample(range(total), count):
        # Find the block containing this index and its start in the full range.
        block_index = bisect_right(ends, index)
        start = ends[block_index - 1] if block_index else 0
        x, y, _ = blocks[block_index]
        # Convert the position inside the block into two image indices.
        first, second = divmod(index - start, len(images[y]) - (x == y))
        # For equal suits, skip the first image itself; both card orders remain possible.
        if x == y and second >= first:
            second += 1
        yield images[x][first], images[y][second], x, y, RULES[x, y]


def generate_pairs(images, dataset_dir, count, random_seed, *, balanced=True):
    """Sample unique ordered pairs uniformly within each outcome or globally."""
    # images contains the paths for one split, grouped by suit; count is the desired total.

    if type(count) is not int or count <= 0:
        raise ValueError("Pair count must be a positive integer")
    
    if type(balanced) is not bool:
        raise ValueError("data.pairs.balanced must be true or false")
    
    if balanced and count % len(OUTCOMES):
        raise ValueError("Balanced pair count must be a multiple of three")

    # Count possible pairs before sampling, without creating all combinations.
    blocks = pair_blocks(images)
    capacities = pair_capacity(blocks)
    # Balanced sampling is limited by the outcome with the fewest possible pairs.
    available = len(OUTCOMES) * min(capacities.values()) if balanced else sum(capacities.values())
    
    if count > available:
        mode = "balanced" if balanced else "unbalanced"
        by_outcome = ", ".join(f"{outcome}={size}" for outcome, size in capacities.items())
        raise ValueError(f"Requested {count} {mode} pairs, maximum is {available} ({by_outcome})")

    # Store paths relative to the raw dataset so the CSV does not depend on its location.
    images = {
        suit: [path.relative_to(dataset_dir).as_posix() for path in sorted(images[suit])]
        for suit in SUITS
    }

    # A local random generator makes the selection repeatable for the same seed.
    rng = random.Random(random_seed)
    
    if balanced:
        # Sample the same number of pairs for each game outcome.
        rows = [row for outcome in OUTCOMES
                for row in sample_pair_rows(images, blocks[outcome], count // len(OUTCOMES), rng)]
    else:
        # Sample from all possible pairs without fixing the outcome distribution.
        all_blocks = [block for outcome in OUTCOMES for block in blocks[outcome]]
        rows = list(sample_pair_rows(images, all_blocks, count, rng))
    
    # Mix the selected rows before saving them in the CSV column order.
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def pair_settings(data):

    # Retrieve pair generation settings
    counts = data["pairs"]["counts"]
    balanced = data["pairs"]["balanced"]

    # Check that all required splits are present
    if not isinstance(counts, dict) or set(counts) != set(SPLITS):
        raise ValueError("data.pairs.counts must contain train, valid and test")

    # Check that balanced is a boolean
    if type(balanced) is not bool:
        raise ValueError("data.pairs.balanced must be true or false")

    for split, count in counts.items():

        # Check that the pair count is a positive integer
        if type(count) is not int or count <= 0:
            raise ValueError(f"{split} pair count must be a positive integer")

        # Check that balanced pairs can be equally distributed across outcomes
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
    # config is the parsed YAML dictionary, including data settings and project.seed.

    counts, balanced = pair_settings(config["data"])

    dataset_dir, pairs_dir = get_paths(config)
    if dataset_dir.resolve() == pairs_dir.resolve() or dataset_dir.resolve() in pairs_dir.resolve().parents:
        raise ValueError("pairs_dir must be outside raw_dir")
    
    # Download or reuse the original data, then collect images separately per split.
    download_dataset(config, dataset_dir)

    split_images = {split: collect_images(dataset_dir / split) for split in SPLITS}

    # Reject identical images across splits and fingerprint the selected files.
    fingerprint = validate_disjoint_splits(split_images)

    # The signature changes when the images, rules or pair settings change.
    signature = hashlib.sha256(json.dumps({
        "version": 2,  # Bump when changing the pair-generation algorithm.
        "images": fingerprint,
        "seed": config["project"]["seed"],
        "pairs": {"counts": counts, "balanced": balanced},
        "columns": PAIR_COLUMNS,
        "rules": sorted((x, y, result) for (x, y), result in RULES.items()),
    }, sort_keys=True).encode()).hexdigest()

    # Reuse existing CSVs only when their signature and file hashes still match.
    if pairs_are_ready(pairs_dir, signature):
        print("Dataset already complete. Reusing existing images and pair CSVs.")
        
        for split in SPLITS:
            print_pair_summary(split, split_images[split], read_pair_rows(pairs_dir, split)["outcome"])
        return
    
    # Generate all splits before writing, so invalid settings leave no partial CSV set.
    pairs = {}
    for offset, split in enumerate(SPLITS):
        try:
            # Give each split a different, reproducible seed.
            pairs[split] = generate_pairs(
                split_images[split], dataset_dir, counts[split],
                config["project"]["seed"] + offset, balanced=balanced,
            )
        except ValueError as error:
            raise ValueError(f"{split}: {error}") from error
    
    pairs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pairs_dir / PAIRS_MANIFEST
    
    # Write new CSVs in a temporary directory before replacing the old ones.
    with TemporaryDirectory(dir=pairs_dir) as temp:
        pending = Path(temp)
        files = {}
        for split, frame in pairs.items():
            output = pending / f"{split}_pairs.csv"
            frame.to_csv(output, index=False)
            files[split] = file_sha256(output)
       
        # Store the hash of each new CSV with the preparation signature.
        pending_manifest = pending / PAIRS_MANIFEST
       
        pending_manifest.write_text(json.dumps({"signature": signature, "files": files}), encoding="utf-8")
        # Remove the old manifest before replacing any CSV.
        manifest_path.unlink(missing_ok=True)
       
        for split, frame in pairs.items():
            output = pairs_dir / f"{split}_pairs.csv"
            (pending / output.name).replace(output)
            print(f"Saved {len(frame)} pairs to {output}")
            print_pair_summary(split, split_images[split], frame["outcome"])
        
        # Mark the set complete only after all CSVs are in place.
        pending_manifest.replace(manifest_path)

