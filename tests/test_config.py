from pathlib import Path
import yaml


def test_config_fractions_and_split():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert abs(sum(config["data"]["split"][s] for s in ("train", "val", "test")) - 1.0) < 1e-9
    assert config["training"]["fractions"] == [0.2, 0.5, 1.0]
    assert config["models"]["suit_classifier"]["num_classes"] == 3
    assert config["models"]["baseline"]["num_classes"] == 3
