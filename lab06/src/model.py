
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAB03_SRC = PROJECT_ROOT / "lab03" / "src"

sys.path.insert(0, str(LAB03_SRC))

from models import CNN, count_parameters


def build_model(config):
    model_name = config["model"]["name"]

    if model_name == "CNN":
        model = CNN()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


if __name__ == "__main__":
    from config import load_config

    config = load_config("lab06/configs/config.yaml")

    model = build_model(config)

    dummy_input = torch.randn(2, 1, 28, 28)
    output = model(dummy_input)

    print("Model created successfully!")
    print("Model:", config["model"]["name"])
    print("Trainable parameters:", count_parameters(model))
    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
