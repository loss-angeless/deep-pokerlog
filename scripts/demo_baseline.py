"""Quick demo: build the baseline from config.yaml and run it on random images.

Run from the project root:  python scripts/demo_baseline.py
"""

import torch

from deep_pokerlog.data.dataset import load_config
from deep_pokerlog.game import OUTCOMES
from deep_pokerlog.models.baseline import BaselineNet


def main():
    config = load_config()
    torch.manual_seed(config["project"]["seed"])

    model = BaselineNet.from_config(config)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"Trainable parameters: {n_params:,}")

    # Two fake batches of 4 cards each.
    size = config["model"]["cnn"]["input_size"]
    image_x = torch.randn(4, 3, size, size)
    image_y = torch.randn(4, 3, size, size)

    with torch.no_grad():
        logits = model(image_x, image_y)
    # Softmax only here, to show probabilities. The model itself returns logits.
    probs = logits.softmax(dim=1)

    print(f"Logits shape: {tuple(logits.shape)}")
    for i, row in enumerate(probs):
        pretty = ", ".join(f"{name}={p:.2f}" for name, p in zip(OUTCOMES, row))
        print(f"pair {i}: {pretty} -> {OUTCOMES[row.argmax()]}")


if __name__ == "__main__":
    main()
