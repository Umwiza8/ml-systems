
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import mlflow

from config import load_config
from data import load_data
from model import build_model
from engine import train_one_epoch, evaluate, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_history(history, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "validation_loss",
                "validation_accuracy",
            ],
        )

        writer.writeheader()
        writer.writerows(history)


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    config = load_config(config_path)

    seed = config["experiment"]["seed"]
    set_seed(seed)

    device = torch.device(config["experiment"]["device"])

    print("Loading Fashion-MNIST...")
    train_loader, validation_loader, test_loader = load_data(config)

    model = build_model(config).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    checkpoint_dir = PROJECT_ROOT / config["checkpoint"]["directory"]
    checkpoint_path = checkpoint_dir / "cnn_checkpoint.pt"

    results_dir = PROJECT_ROOT / "lab06" / "results"
    history_path = results_dir / "training_history.csv"

    history = []

    tracking_path = PROJECT_ROOT / config["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(tracking_path.resolve().as_uri())

    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="CNN_baseline"):

        mlflow.log_params({
            "model": config["model"]["name"],
            "dataset": config["dataset"]["name"],
            "seed": seed,
            "epochs": config["training"]["epochs"],
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["learning_rate"],
            "optimizer": config["training"]["optimizer"],
            "loss": config["training"]["loss"],
            "num_workers": config["training"]["num_workers"],
        })

        mlflow.log_param("train_size", len(train_loader.dataset))
        mlflow.log_param("validation_size", len(validation_loader.dataset))
        mlflow.log_param("test_size", len(test_loader.dataset))

        print("\nStarting training...\n")

        for epoch in range(1, config["training"]["epochs"] + 1):

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
            )

            validation_loss, validation_accuracy = evaluate(
                model,
                validation_loader,
                criterion,
                device,
            )

            epoch_results = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }

            history.append(epoch_results)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                },
                step=epoch,
            )

            print(
                f"Epoch [{epoch}/{config['training']['epochs']}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Accuracy: {train_accuracy:.2f}% "
                f"Validation Loss: {validation_loss:.4f} "
                f"Validation Accuracy: {validation_accuracy:.2f}%"
            )

            if config["checkpoint"]["save_every_epoch"]:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    history,
                    config,
                    checkpoint_path,
                )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion,
            device,
        )

        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        })

        save_history(history, history_path)

        mlflow.log_artifact(str(history_path))
        mlflow.log_artifact(str(checkpoint_path))

        print("\nTraining completed!")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.2f}%")
        print(f"Training history: {history_path}")
        print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()

