import csv
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import load_config
from data import load_data
from model import build_model
from engine import train_one_epoch, evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(name, model, learning_rate):
    if name == "Adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    if name == "SGD":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(name, optimizer):
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=5,
            gamma=0.1
        )

    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=10
        )

    if name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=2
        )

    raise ValueError(f"Unknown scheduler: {name}")


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    base_config = load_config(config_path)

    device = torch.device(base_config["experiment"]["device"])
    seed = base_config["experiment"]["seed"]
    learning_rate = base_config["training"]["learning_rate"]

    experiments = [
        ("Adam", "StepLR"),
        ("Adam", "CosineAnnealingLR"),
        ("Adam", "ReduceLROnPlateau"),
        ("SGD", "StepLR"),
        ("SGD", "CosineAnnealingLR"),
        ("SGD", "ReduceLROnPlateau")
    ]

    results = []

    print("OPTIMIZER AND SCHEDULER EXPERIMENT")
    print("=" * 70)

    for optimizer_name, scheduler_name in experiments:
        print(f"\nTesting {optimizer_name} + {scheduler_name}")

        config = deepcopy(base_config)
        config["training"]["batch_size"] = 128
        config["training"]["num_workers"] = 0
        config["training"]["epochs"] = 10

        set_seed(seed)

        train_loader, validation_loader, test_loader = load_data(config)

        model = build_model(config).to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = build_optimizer(
            optimizer_name,
            model,
            learning_rate
        )

        scheduler = build_scheduler(
            scheduler_name,
            optimizer
        )

        start_time = time.perf_counter()

        best_validation_accuracy = 0.0

        for epoch in range(1, 11):
            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            validation_loss, validation_accuracy = evaluate(
                model,
                validation_loader,
                criterion,
                device
            )

            if scheduler_name == "ReduceLROnPlateau":
                scheduler.step(validation_loss)
            else:
                scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            best_validation_accuracy = max(
                best_validation_accuracy,
                validation_accuracy
            )

            print(
                f"Epoch {epoch}/10 | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2f}% | "
                f"Val Loss: {validation_loss:.4f} | "
                f"Val Acc: {validation_accuracy:.2f}% | "
                f"LR: {current_lr:.6f}"
            )

        training_time = time.perf_counter() - start_time

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        result = {
            "optimizer": optimizer_name,
            "scheduler": scheduler_name,
            "training_time_seconds": round(training_time, 3),
            "best_validation_accuracy": round(
                best_validation_accuracy, 2
            ),
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_accuracy, 2),
            "final_learning_rate": optimizer.param_groups[0]["lr"]
        }

        results.append(result)

        print(f"\nFinal test accuracy: {test_accuracy:.2f}%")
        print(f"Final test loss: {test_loss:.4f}")
        print(f"Training time: {training_time:.2f} seconds")

        del model
        del optimizer
        del scheduler
        del train_loader
        del validation_loader
        del test_loader

    results_dir = PROJECT_ROOT / "lab06" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "optimizer_scheduler_comparison.csv"

    fieldnames = [
        "optimizer",
        "scheduler",
        "training_time_seconds",
        "best_validation_accuracy",
        "test_loss",
        "test_accuracy",
        "final_learning_rate"
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nFINAL COMPARISON")
    print("=" * 70)

    for result in results:
        print(result)

    best = max(results, key=lambda item: item["test_accuracy"])

    print("\nBest test accuracy:")
    print(f"Optimizer: {best['optimizer']}")
    print(f"Scheduler: {best['scheduler']}")
    print(f"Test accuracy: {best['test_accuracy']}%")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
