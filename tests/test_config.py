from pathlib import Path
import yaml


def test_config_fractions_and_split():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "config" / "config.yaml").read_text(encoding="utf-8")
    )

    fractions = config["training"]["fractions"]
    assert all(0 < f <= 1.0 for f in fractions)
    assert fractions and len(set(fractions)) == len(fractions)

    splits = config["data"]["splits"]
    assert set(splits.keys()) == {"train", "valid", "test"}

    for split in splits.values():
        assert split["pairs_per_outcome"] > 0
