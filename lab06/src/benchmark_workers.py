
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
from engine import train_one_epoch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    base_config = load_config(config_path)

    device = torch.device(base_config["experiment"]["device"])
    seed = base_config["experiment"]["seed"]

    worker_values = [0, 1, 2, 4, 8]
    results = []

    print("DATA LOADER WORKER EXPERIMENT")
    print("=" * 55)

    for workers in worker_values:
        print(f"\nTesting num_workers = {workers}")

        config = deepcopy(base_config)
        config["training"]["num_workers"] = workers

        set_seed(seed)

        train_loader, _, _ = load_data(config)

        model = build_model(config).to(device)
        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"]
        )

        start_time = time.perf_counter()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        elapsed = time.perf_counter() - start_time

        samples_per_second = len(train_loader.dataset) / elapsed

        result = {
            "num_workers": workers,
            "epoch_seconds": round(elapsed, 3),
            "samples_per_second": round(samples_per_second, 2),
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_accuracy, 2)
        }

        results.append(result)

        print(f"Epoch time: {elapsed:.2f} seconds")
        print(f"Throughput: {samples_per_second:.2f} samples/second")
        print(f"Training accuracy: {train_accuracy:.2f}%")

    results_dir = PROJECT_ROOT / "lab06" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "worker_comparison.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "num_workers",
                "epoch_seconds",
                "samples_per_second",
                "train_loss",
                "train_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nWORKER COMPARISON")
    print("=" * 55)

    for result in results:
        print(result)

    fastest = min(results, key=lambda item: item["epoch_seconds"])

    print("\nFastest configuration:")
    print(f"num_workers = {fastest['num_workers']}")
    print(f"Epoch time = {fastest['epoch_seconds']} seconds")

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
