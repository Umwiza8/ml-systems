
import csv
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import psutil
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


def get_memory_mb(process):
    return process.memory_info().rss / (1024 ** 2)


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    base_config = load_config(config_path)

    device = torch.device(base_config["experiment"]["device"])
    seed = base_config["experiment"]["seed"]

    batch_sizes = [32, 64, 128, 256, 512]
    results = []

    process = psutil.Process()

    print("BATCH SIZE EXPERIMENT")
    print("=" * 65)

    for batch_size in batch_sizes:
        print(f"\nTesting batch size = {batch_size}")

        config = deepcopy(base_config)
        config["training"]["batch_size"] = batch_size
        config["training"]["num_workers"] = 0
        config["training"]["epochs"] = 5

        set_seed(seed)

        train_loader, validation_loader, test_loader = load_data(config)

        model = build_model(config).to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"]
        )

        peak_memory = get_memory_mb(process)
        total_training_time = 0

        for epoch in range(1, 6):
            start_memory = get_memory_mb(process)
            peak_memory = max(peak_memory, start_memory)

            start_time = time.perf_counter()

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            epoch_time = time.perf_counter() - start_time
            total_training_time += epoch_time

            peak_memory = max(
                peak_memory,
                get_memory_mb(process)
            )

            print(
                f"Epoch {epoch}/5 | "
                f"Time: {epoch_time:.2f}s | "
                f"Loss: {train_loss:.4f} | "
                f"Accuracy: {train_accuracy:.2f}%"
            )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        peak_memory = max(
            peak_memory,
            get_memory_mb(process)
        )

        total_samples = len(train_loader.dataset) * 5

        throughput = total_samples / total_training_time

        result = {
            "batch_size": batch_size,
            "training_time_seconds": round(total_training_time, 3),
            "average_epoch_seconds": round(
                total_training_time / 5, 3
            ),
            "throughput_samples_per_second": round(
                throughput, 2
            ),
            "peak_memory_mb": round(peak_memory, 2),
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_accuracy, 2)
        }

        results.append(result)

        print(f"Final test loss: {test_loss:.4f}")
        print(f"Final test accuracy: {test_accuracy:.2f}%")
        print(f"Peak process memory: {peak_memory:.2f} MB")
        print(f"Average throughput: {throughput:.2f} samples/second")

        del model
        del optimizer
        del train_loader
        del validation_loader
        del test_loader

    results_dir = PROJECT_ROOT / "lab06" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "batch_size_comparison.csv"

    fieldnames = [
        "batch_size",
        "training_time_seconds",
        "average_epoch_seconds",
        "throughput_samples_per_second",
        "peak_memory_mb",
        "test_loss",
        "test_accuracy"
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nBATCH SIZE COMPARISON")
    print("=" * 65)

    for result in results:
        print(result)

    fastest = max(
        results,
        key=lambda item: item["throughput_samples_per_second"]
    )

    print("\nHighest throughput:")
    print(f"Batch size: {fastest['batch_size']}")
    print(
        f"Throughput: "
        f"{fastest['throughput_samples_per_second']} samples/second"
    )

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
