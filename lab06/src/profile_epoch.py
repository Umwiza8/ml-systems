
import csv
from pathlib import Path

import torch
import torch.nn as nn

from config import load_config
from data import load_data
from model import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    config = load_config(config_path)

    device = torch.device(config["experiment"]["device"])

    print("Loading Fashion-MNIST...")

    train_loader, _, _ = load_data(config)

    model = build_model(config).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    model.train()

    activities = [torch.profiler.ProfilerActivity.CPU]

    print("\nProfiling one training epoch...\n")

    with torch.profiler.profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False
    ) as profiler:

        data_iterator = iter(train_loader)

        for batch_number in range(len(train_loader)):

            with torch.profiler.record_function("Data Loading"):
                images, labels = next(data_iterator)
                images = images.to(device)
                labels = labels.to(device)

            optimizer.zero_grad()

            with torch.profiler.record_function("Forward Pass"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            with torch.profiler.record_function("Backward Pass"):
                loss.backward()

            with torch.profiler.record_function("Optimizer Step"):
                optimizer.step()

            profiler.step()

    print("\nProcessing profiling results...")

    results = {}

    for event in profiler.key_averages():
        if event.key in [
            "Data Loading",
            "Forward Pass",
            "Backward Pass",
            "Optimizer Step"
        ]:
            results[event.key] = event.cpu_time_total / 1000

    if not results:
        raise RuntimeError("No profiling results were collected.")

    total_time = sum(results.values())

    results_dir = PROJECT_ROOT / "lab06" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "profiling_results.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(["stage", "time_ms", "percentage"])

        for stage, time_ms in results.items():
            percentage = (time_ms / total_time) * 100

            writer.writerow([
                stage,
                round(time_ms, 3),
                round(percentage, 2)
            ])

    trace_path = results_dir / "profiling_trace.json"
    profiler.export_chrome_trace(str(trace_path))

    print("\nPROFILING RESULTS")
    print("-" * 50)

    for stage, time_ms in results.items():
        percentage = (time_ms / total_time) * 100

        print(
            f"{stage}: {time_ms:.2f} ms "
            f"({percentage:.2f}%)"
        )

    print("-" * 50)
    print(f"Total measured time: {total_time:.2f} ms")

    print("\nFiles saved successfully:")
    print(f"CSV: {csv_path}")
    print(f"Trace: {trace_path}")


if __name__ == "__main__":
    main()
