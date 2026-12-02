
import csv
import copy
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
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

BATCH_SIZE = 128
CALIBRATION_SIZE = 500
SEED = 42


class QuantizableCNN(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.quant = torch.ao.quantization.QuantStub()
        self.model = model
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def prepare_data():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(
        len(train_dataset), generator=generator
    )[:CALIBRATION_SIZE].tolist()

    calibration_dataset = Subset(train_dataset, indices)

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return calibration_loader, test_loader


def fuse_model(model):

    torch.ao.quantization.fuse_modules(
        model.model,
        [
            ["features.0", "features.1"],
            ["features.3", "features.4"],
            ["features.6", "features.7"],
            ["features.8", "features.9"],
            ["classifier.1", "classifier.2"]
        ],
        inplace=True
    )

    return model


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


def save_and_measure_size(model, path):

    torch.save(model, path)
    return os.path.getsize(path) / (1024 ** 2)


def main():

    print("STATIC QUANTIZATION EXPERIMENT")
    print("=" * 60)
    print("Backend:", torch.backends.quantized.engine)

    torch.manual_seed(SEED)

    calibration_loader, test_loader = prepare_data()

    # Load original trained model
    original_model = OversizedCNN()

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    original_model.load_state_dict(state_dict)
    original_model.eval()

    baseline_accuracy = evaluate(original_model, test_loader)
    baseline_latency = measure_latency(original_model)

    baseline_path = os.path.join(
        CHECKPOINT_DIR, "static_baseline.pth"
    )

    baseline_size = save_and_measure_size(
        original_model, baseline_path
    )

    # Prepare a separate model for static quantization
    model = QuantizableCNN(copy.deepcopy(original_model))
    model.eval()

    model = fuse_model(model)

    model.qconfig = torch.ao.quantization.get_default_qconfig(
        "onednn"
    )

    torch.ao.quantization.prepare(model, inplace=True)

    print("\nCALIBRATION")
    print("-" * 40)
    print("Calibration images:", CALIBRATION_SIZE)

    # Run calibration using representative training images
    with torch.inference_mode():

        for images, _ in calibration_loader:
            model(images)

    print("Calibration completed.")

    # Convert to quantized model
    quantized_model = torch.ao.quantization.convert(
        model, inplace=False
    )

    quantized_model.eval()

    quantized_accuracy = evaluate(
        quantized_model, test_loader
    )

    quantized_latency = measure_latency(
        quantized_model
    )

    quantized_path = os.path.join(
        CHECKPOINT_DIR, "static_quantized.pth"
    )

    quantized_size = save_and_measure_size(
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
            "model": "static_quantized",
            "backend": "onednn",
            "accuracy": quantized_accuracy,
            "size_mb": quantized_size,
            "latency_ms": quantized_latency
        }
    ]

    output_path = os.path.join(
        RESULTS_DIR, "static_quantization_results.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nSTATIC QUANTIZATION RESULTS")
    print("=" * 60)

    for result in results:

        print(
            f"{result['model']} | "
            f"Accuracy: {result['accuracy']:.2f}% | "
            f"Size: {result['size_mb']:.4f} MB | "
            f"Latency: {result['latency_ms']:.4f} ms"
        )

    print("\nSaved results:", output_path)
    print("Saved model:", quantized_path)


if __name__ == "__main__":
    main()
