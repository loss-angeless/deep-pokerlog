import kagglehub
import shutil
import pandas as pd
from pathlib import Path

DATASET = "gpiosenka/cards-image-datasetclassification"
DATASET_DIR = Path("src/deep_pokerlog/data/cards-image-datasetclassification")

REMOVE_CLASSES = ["diamond", "joker"]


def is_target(value):
    if pd.isna(value):
        return False

    value = str(value).lower()
    return any(cls in value for cls in REMOVE_CLASSES)


# 1. Download dataset if not already present
if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
    print("Dataset already exists. Skipping download.")
else:
    print("Downloading dataset...")

    downloaded_path = kagglehub.dataset_download(DATASET)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(downloaded_path, DATASET_DIR, dirs_exist_ok=True)

    print("Dataset downloaded successfully.")


# 2. Remove Diamonds and Joker folders
for split in ["train", "test", "valid"]:
    split_dir = DATASET_DIR / split

    if not split_dir.exists():
        print(f"Skipping missing folder: {split}")
        continue

    for class_dir in split_dir.iterdir():
        if class_dir.is_dir() and is_target(class_dir.name):
            print(f"Removing class: {class_dir.name} ({split})")
            shutil.rmtree(class_dir)


# 3. Filter CSV files
for csv_file in DATASET_DIR.rglob("*.csv"):
    print(f"Processing CSV: {csv_file}")

    df = pd.read_csv(csv_file)

    mask = df.apply(
        lambda row: row.astype(str).str.contains(
            r"diamond|joker",
            case=False,
            regex=True
        ).any(),
        axis=1
    )

    removed = mask.sum()
    df = df[~mask]

    df.to_csv(csv_file, index=False)

    print(f"Removed {removed} rows.")


print("\nDataset preparation completed!")
