import torch

from deep_pokerlog.data.dataset import load_config, prepare_dataset
from deep_pokerlog.data.pairs import load_pair_datasets
from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.baseline import BaselineNet
from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcomes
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

    datasets = load_pair_datasets(config)
    logic_model = build_deepproblog_model(config, suit_classifier, datasets)
    logic_model.eval()
    with torch.no_grad():
        probabilities = predict_outcomes(logic_model, datasets["test"])
    print("DeepProbLog connected: " + ", ".join(
        f"P({outcome})={probability.item():.4f}"
        for outcome, probability in zip(OUTCOMES, probabilities)
    ))
    print(f"Device: {device}. Models are untrained; training and evaluation are not implemented yet.")

    # TODO: Train models
    # TODO: Evaluate results
