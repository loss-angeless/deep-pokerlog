from deep_pokerlog.data.dataset import load_config, prepare_dataset


def main() -> None:
    # Load configuration
    config = load_config()

    # Start application
    print(f"Project: {config['project']['name']}")
    print(f"Team: {config['project']['team']}")

    prepare_dataset(config)
    print("Dataset ready. Training and evaluation are not implemented yet.")

    # TODO: Initialize models
    # TODO: Train models
    # TODO: Evaluate results


if __name__ == "__main__":
    main()
