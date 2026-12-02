
import csv
import os
import sys
import time
import io

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, os.path.abspath("lab07/src"))

from models import OversizedCNN


torch.backends.quantized.engine = "onednn"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB07_DIR = os.path.join(BASE_DIR, "..", "lab07")

CHECKPOINT_PATH = os.path.join(
    LAB07_DIR, "checkpoints", "baseline_cnn.pth"
)

DATA_DIR = os.path.join(LAB07_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 256


def prepare_test_data():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    return DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def measure_latency(model):

    model.eval()

    sample = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():

        for _ in range(30):
            model(sample)

        iterations = 200

        start = time.perf_counter()

        for _ in range(iterations):
            model(sample)

        end = time.perf_counter()

    return (end - start) * 1000 / iterations


def measure_size(model, path):

    torch.save(model, path)

    return os.path.getsize(path) / (1024 ** 2)


def main():

    print("DYNAMIC QUANTIZATION EXPERIMENT")
    print("=" * 60)
    print("Backend:", torch.backends.quantized.engine)

    model = OversizedCNN()

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    test_loader = prepare_test_data()

    baseline_accuracy = evaluate(model, test_loader)
    baseline_latency = measure_latency(model)

    baseline_path = os.path.join(
        CHECKPOINT_DIR, "dynamic_baseline.pth"
    )

    baseline_size = measure_size(model, baseline_path)

    print("\nBASELINE MODEL")
    print("-" * 40)
    print(f"Accuracy: {baseline_accuracy:.2f}%")
    print(f"Size: {baseline_size:.4f} MB")
    print(f"Latency: {baseline_latency:.4f} ms")

    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8
    )

    quantized_model.eval()

    quantized_accuracy = evaluate(
        quantized_model, test_loader
    )

    quantized_latency = measure_latency(
        quantized_model
    )

    quantized_path = os.path.join(
        CHECKPOINT_DIR, "dynamic_quantized.pth"
    )

    quantized_size = measure_size(
        quantized_model, quantized_path
    )

    results = [
        {
            "model": "baseline",
            "backend": "onednn",
            "accuracy": baseline_accuracy,
            "size_mb": baseline_size,
            "latency_ms": baseline_latency
        },
        {
            "model": "dynamic_quantized",
            "backend": "onednn",
            "accuracy": quantized_accuracy,
            "size_mb": quantized_size,
            "latency_ms": quantized_latency
        }
    ]

    output_path = os.path.join(
        RESULTS_DIR, "dynamic_quantization_results.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nDYNAMIC QUANTIZATION RESULTS")
    print("=" * 60)

    for result in results:

        print(
            f"{result['model']} | "
            f"Accuracy: {result['accuracy']:.2f}% | "
            f"Size: {result['size_mb']:.4f} MB | "
            f"Latency: {result['latency_ms']:.4f} ms"
        )

    size_reduction = (
        (baseline_size - quantized_size) / baseline_size
    ) * 100

    accuracy_difference = (
        quantized_accuracy - baseline_accuracy
    )

    latency_change = (
        (baseline_latency - quantized_latency) / baseline_latency
    ) * 100

    print("\nCOMPARISON")
    print("-" * 40)
    print(f"Size reduction: {size_reduction:.2f}%")
    print(f"Accuracy difference: {accuracy_difference:.2f} percentage points")
    print(f"Latency improvement: {latency_change:.2f}%")

    print("\nSaved results:", output_path)
    print("Saved model:", quantized_path)


if __name__ == "__main__":
    main()
