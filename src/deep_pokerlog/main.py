from argparse import ArgumentParser
from pathlib import Path

import torch

from deep_pokerlog.data.dataset import load_config, prepare_dataset


def resolve_device(config):

    configured_device = config["model"]["device"]

    if configured_device == "auto":
        configured_device = "cuda" if torch.cuda.is_available() else "cpu"
    
    return torch.device(configured_device)


def main(config=None) -> None:

    if config is None:
        config = load_config()
    
    pipeline = config["pipeline"]
    
    stages = pipeline["stages"] 
    supported = ("prepare", "train", "evaluate", "analyze")
    if (not isinstance(stages, list) or not stages
            or any(stage not in supported for stage in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError(f"pipeline.stages must list distinct stages from {supported}")

    models = pipeline.get("models")

    # we care about only when the stages included also train or/and evaluate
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

        elif stage == "analyze":
            from deep_pokerlog.scripts.compare_experiments import run_analysis
            run_analysis(config)


def cli() -> None:

    parser = ArgumentParser(description="Run Deep PokerLog using a YAML configuration.")
    parser.add_argument("--config", type=Path, help="Path to a YAML configuration")
    args = parser.parse_args()

    if args.config is None:
        parser.error("select a YAML file with --config, for example config/train_baseline_full.yaml")

    main(load_config(args.config) if args.config is not None else None)
