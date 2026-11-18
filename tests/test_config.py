from pathlib import Path
import yaml


def test_config_fractions_and_split():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "config" / "example.yaml").read_text(encoding="utf-8")
    )

    fractions = config["training"]["fractions"]
    assert all(0 < f <= 1.0 for f in fractions)
    assert fractions and len(set(fractions)) == len(fractions)

    pairs = config["data"]["pairs"]
    assert type(pairs["balanced"]) is bool
    assert set(pairs["counts"]) == {"train", "valid", "test"}
    assert all(type(count) is int and count > 0 for count in pairs["counts"].values())
    if pairs["balanced"]:
        assert all(count % 3 == 0 for count in pairs["counts"].values())

    baseline, deepproblog = (
        yaml.safe_load((root / "config" / name).read_text(encoding="utf-8"))
        for name in ("train_baseline_full.yaml", "train_deepproblog_full.yaml")
    )
    assert baseline["data"] == deepproblog["data"]
    assert baseline["project"]["seed"] == deepproblog["project"]["seed"]
