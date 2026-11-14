import torch

from deep_pokerlog.data.dataset import load_config, prepare_dataset
from deep_pokerlog.models.baseline import BaselineNet
from deep_pokerlog.models.suit_classifier import SuitClassifier


def main() -> None:
    # Load configuration
    config = load_config()

    # Start application
    print(f"Project: {config['project']['name']}")
    print(f"Team: {config['project']['team']}")

    prepare_dataset(config)
    print("Dataset ready.")

    torch.manual_seed(config["project"]["seed"])
    configured_device = config["model"]["device"]
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if configured_device == "auto" else torch.device(configured_device)

    
    baseline = BaselineNet.from_config(config).to(device)
    suit_classifier = SuitClassifier.from_config(config).to(device)
    print(f"Baseline initialized: {sum(p.numel() for p in baseline.parameters()):,} parameters")
    print(f"Suit classifier initialized: {sum(p.numel() for p in suit_classifier.parameters()):,} parameters")
    print(f"Device: {device}. Models are untrained; training and evaluation are not implemented yet.")

    # TODO: Train models
    # TODO: Evaluate results
