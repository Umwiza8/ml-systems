
from pathlib import Path

import yaml


def load_config(config_path):
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    validate_config(config)

    return config


def validate_config(config):
    required_sections = [
        "experiment",
        "dataset",
        "model",
        "training",
        "checkpoint",
        "mlflow",
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")

    dataset = config["dataset"]
    training = config["training"]

    if dataset["train_size"] + dataset["validation_size"] != 60000:
        raise ValueError("Training and validation sizes must total 60000.")

    if training["batch_size"] <= 0:
        raise ValueError("Batch size must be greater than zero.")

    if training["epochs"] <= 0:
        raise ValueError("Epochs must be greater than zero.")

    if training["num_workers"] < 0:
        raise ValueError("Number of workers cannot be negative.")


if __name__ == "__main__":
    config = load_config("lab06/configs/config.yaml")

    print("Configuration loaded successfully!")
    print("Experiment:", config["experiment"]["name"])
    print("Model:", config["model"]["name"])
    print("Batch size:", config["training"]["batch_size"])
    print("Learning rate:", config["training"]["learning_rate"])
