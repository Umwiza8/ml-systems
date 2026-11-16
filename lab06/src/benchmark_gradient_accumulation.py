
import csv
import random
import time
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


def train_with_accumulation(
    model,
    loader,
    criterion,
    optimizer,
    device,
    accumulation_steps=4
):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    accumulated_samples = 0
    batches_in_group = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_samples = labels.size(0)

        # Accumulate gradients weighted by the number of samples.
        (loss * batch_samples).backward()

        accumulated_samples += batch_samples
        batches_in_group += 1

        total_loss += loss.item() * batch_samples

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_samples

        if batches_in_group == accumulation_steps:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated_samples)

            optimizer.step()
            optimizer.zero_grad()

            accumulated_samples = 0
            batches_in_group = 0

    # Handle any remaining mini-batches at the end of the epoch.
    if accumulated_samples > 0:
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(accumulated_samples)

        optimizer.step()
        optimizer.zero_grad()

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


def run_experiment(
    experiment_name,
    config,
    batch_size,
    use_accumulation=False
):
    device = torch.device(config["experiment"]["device"])
    seed = config["experiment"]["seed"]

    set_seed(seed)

    config["training"]["batch_size"] = batch_size
    config["training"]["num_workers"] = 0

    train_loader, validation_loader, test_loader = load_data(config)

    model = build_model(config).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    history = []

    print(f"\n{experiment_name}")
    print("=" * 60)

    start_time = time.perf_counter()

    for epoch in range(1, 6):

        if use_accumulation:
            train_loss, train_accuracy = train_with_accumulation(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                accumulation_steps=4
            )
        else:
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

        history.append({
            "experiment": experiment_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy
        })

        print(
            f"Epoch {epoch}/5 | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Acc: {validation_accuracy:.2f}%"
        )

    training_time = time.perf_counter() - start_time

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    result = {
        "experiment": experiment_name,
        "training_time_seconds": round(training_time, 3),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_accuracy, 2)
    }

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")

    del model
    del optimizer
    del train_loader
    del validation_loader
    del test_loader

    return result, history


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    base_config = load_config(config_path)

    print("GRADIENT ACCUMULATION EXPERIMENT")
    print("=" * 60)

    results = []
    all_history = []

    # Experiment A: ordinary batch size 256.
    config_a = {
        key: value.copy() if isinstance(value, dict) else value
        for key, value in base_config.items()
    }

    result_a, history_a = run_experiment(
        "Normal_Batch_256",
        config_a,
        batch_size=256,
        use_accumulation=False
    )

    results.append(result_a)
    all_history.extend(history_a)

    # Experiment B: batch size 64 with accumulation of 4.
    config_b = {
        key: value.copy() if isinstance(value, dict) else value
        for key, value in base_config.items()
    }

    result_b, history_b = run_experiment(
        "Accumulation_64x4",
        config_b,
        batch_size=64,
        use_accumulation=True
    )

    results.append(result_b)
    all_history.extend(history_b)

    results_dir = PROJECT_ROOT / "lab06" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "gradient_accumulation_comparison.csv"
    history_path = results_dir / "gradient_accumulation_history.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment",
                "training_time_seconds",
                "test_loss",
                "test_accuracy"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment",
                "epoch",
                "train_loss",
                "train_accuracy",
                "validation_loss",
                "validation_accuracy"
            ]
        )
        writer.writeheader()
        writer.writerows(all_history)

    print("\nFINAL COMPARISON")
    print("=" * 60)

    for result in results:
        print(result)

    print(f"\nSummary saved to: {summary_path}")
    print(f"History saved to: {history_path}")


if __name__ == "__main__":
    main()
