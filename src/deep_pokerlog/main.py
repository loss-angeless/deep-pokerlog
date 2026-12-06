from argparse import ArgumentParser
from pathlib import Path

import torch

from deep_pokerlog.data.dataset import PROJECT_ROOT, load_config, prepare_dataset


def resolve_device(config):
    configured_device = config["model"]["device"]
    if configured_device == "auto":
        configured_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(configured_device)


def run_demo(config):
    from deep_pokerlog.data.pairs import load_pair_datasets
    from deep_pokerlog.game import OUTCOMES
    from deep_pokerlog.models.baseline import BaselineNet
    from deep_pokerlog.models.deepproblog import build_deepproblog_model, predict_outcomes
    from deep_pokerlog.models.suit_classifier import SuitClassifier

    torch.manual_seed(config["project"]["seed"])
    device = resolve_device(config)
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
    print(f"Device: {device}. Demo uses untrained models.")

def run_analysis(config):
    from deep_pokerlog.analysis.comparison import run_comparison
    from deep_pokerlog.analysis.visualization import generate_comparison_plots

    outputs = config["outputs"]
    output_dir = PROJECT_ROOT / outputs["dir"] / outputs["experiment_name"]

    print(f"Analyzing saved experiments in: {output_dir}")

    results = run_comparison(output_dir)
    plots = generate_comparison_plots(output_dir)

    print("\n=== ANALYSIS COMPLETED ===")
    print(f"Results directory: {results['output_dir']}")

    print("\n=== AGGREGATED RESULTS ===")
    print(results["aggregated"].to_string(index=False))

    print("\n=== STATISTICAL ANALYSIS ===")
    print(results["statistics"].to_string(index=False))

    print("\n=== GENERATED PLOTS ===")
    for name, path in plots.items():
        print(f"{name}: {path}")

    slides_dir = config.get("analysis", {}).get("slide_figures_dir")
    if slides_dir:
        from deep_pokerlog.analysis.slide_figures import export_slide_figures

        figures = export_slide_figures(
            output_dir,
            PROJECT_ROOT / slides_dir,
            fractions=config["training"]["fractions"],
            seed=config["project"]["seed"],
        )
        print("\n=== SLIDE FIGURES ===")
        for name, path in figures.items():
            print(f"{name}: {path}")

def main(config=None) -> None:
    if config is None:
        config = load_config()
    pipeline = config.get("pipeline", {})
    # Configurations from before stage selection keep their original entry point.
    stages = pipeline.get("stages", ["prepare", "demo"])
    supported = ("prepare", "train", "evaluate", "demo", "analyze")
    if (not isinstance(stages, list) or not stages
            or any(stage not in supported for stage in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError(f"pipeline.stages must list distinct stages from {supported}")
    models = pipeline.get("models")
    if ("train" in stages or "evaluate" in stages) and (
        not isinstance(models, list) or not models
        or any(model not in ("baseline", "deepproblog") for model in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("pipeline.models must list baseline, deepproblog, or both")

    print(f"Project: {config['project']['name']}")
    print(f"Team: {config['project']['team']}")
    for stage in stages:
        if stage == "prepare":
            prepare_dataset(config)
            print("Dataset ready.")
        elif stage == "train":
            device = resolve_device(config)
            for model in models:
                if model == "baseline":
                    from deep_pokerlog.training.train_baseline import train_baseline

                    train_baseline(config, device)
                else:
                    from deep_pokerlog.training.train_deepproblog import train_deepproblog

                    train_deepproblog(config, device)
        elif stage == "evaluate":
            from deep_pokerlog.evaluation.evaluate import evaluate

            evaluate(config, resolve_device(config), models)
        elif stage == "demo":
            run_demo(config)
        elif stage == "analyze":
            run_analysis(config)


def cli() -> None:
    parser = ArgumentParser(description="Run Deep PokerLog using a YAML configuration.")
    parser.add_argument("--config", type=Path, help="Path to a YAML configuration")
    args = parser.parse_args()
    if args.config is None and not (PROJECT_ROOT / "config/config.yaml").is_file():
        parser.error("select a YAML file with --config, for example config/train_baseline_full.yaml")
    main(load_config(args.config) if args.config is not None else None)
