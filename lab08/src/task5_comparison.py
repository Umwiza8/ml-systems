
import os
import sys
import csv
import time
import copy
import io

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ==================================================
# PATHS AND IMPORTS
# ==================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAB08_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_DIR = os.path.abspath(os.path.join(LAB08_DIR, ".."))
LAB07_DIR = os.path.join(PROJECT_DIR, "lab07")
LAB07_SRC = os.path.join(LAB07_DIR, "src")

sys.path.insert(0, LAB07_SRC)

from models import OversizedCNN
from structured_pruning import CompactCNN
from distillation import StudentCNN


# ==================================================
# CONFIGURATION
# ==================================================

torch.backends.quantized.engine = "onednn"
torch.manual_seed(42)

DATA_DIR = os.path.join(LAB07_DIR, "data")
LAB07_CHECKPOINTS = os.path.join(LAB07_DIR, "checkpoints")

CHECKPOINT_DIR = os.path.join(LAB08_DIR, "checkpoints")
RESULTS_DIR = os.path.join(LAB08_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


# ==================================================
# STATIC QUANTIZATION MODEL
# ==================================================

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


# ==================================================
# DATA
# ==================================================

def get_transform():

    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


def prepare_data():

    transform = get_transform()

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

    # Use the same 500-image calibration selection as Task 3.
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:500].tolist()

    calibration_dataset = Subset(train_dataset, indices)

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    return calibration_loader, test_loader


# ==================================================
# LOAD CHECKPOINTS
# ==================================================

def load_state_dict(model, filename):

    path = os.path.join(LAB07_CHECKPOINTS, filename)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def load_dynamic_model():

    path = os.path.join(
        CHECKPOINT_DIR,
        "dynamic_quantized.pth"
    )

    model = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model.eval()
    return model


# ==================================================
# REBUILD STATIC QUANTIZED MODEL
# ==================================================

def build_static_quantized_model(calibration_loader):

    print("\nRebuilding static quantized model...")

    baseline = load_state_dict(
        OversizedCNN(),
        "baseline_cnn.pth"
    )

    model = QuantizableCNN(copy.deepcopy(baseline))
    model.eval()

    # Fuse convolution + ReLU and Linear + ReLU layers.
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

    model.qconfig = torch.ao.quantization.get_default_qconfig("onednn")

    torch.ao.quantization.prepare(
        model,
        inplace=True
    )

    # Calibrate using 500 training images.
    print("Calibrating with 500 training images...")

    with torch.inference_mode():

        for images, _ in calibration_loader:
            model(images)

    # Convert the model to quantized operations.
    quantized_model = torch.ao.quantization.convert(
        model,
        inplace=False
    )

    quantized_model.eval()

    print("Static quantization completed.")

    return quantized_model


# ==================================================
# EVALUATION
# ==================================================

def evaluate(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in test_loader:

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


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


# ==================================================
# SAVE MODEL AND MEASURE SIZE
# ==================================================

def save_model_and_get_size(model, filename):

    path = os.path.join(CHECKPOINT_DIR, filename)

    # Save the state dictionary instead of the full Python model.
    torch.save(model.state_dict(), path)

    return os.path.getsize(path) / (1024 ** 2)


# ==================================================
# MAIN
# ==================================================

def main():

    print("TASK 5: COMBINED MODEL COMPRESSION")
    print("=" * 65)
    print("Quantization backend:", torch.backends.quantized.engine)

    calibration_loader, test_loader = prepare_data()

    # 1. Baseline
    print("\nLoading baseline model...")

    baseline = load_state_dict(
        OversizedCNN(),
        "baseline_cnn.pth"
    )

    # 2. Structured pruning
    print("Loading structured pruned model...")

    pruned = load_state_dict(
        CompactCNN([16, 32, 64, 128]),
        "structured_50.pth"
    )

    # 3. Knowledge distillation
    print("Loading distilled model...")

    distilled = load_state_dict(
        StudentCNN(),
        "student_distilled.pth"
    )

    # 4. Dynamic quantization
    print("Loading dynamic quantized model...")

    dynamic_quantized = load_dynamic_model()

    # 5. Static quantization
    # Rebuild it instead of loading the incompatible old checkpoint.
    static_quantized = build_static_quantized_model(
        calibration_loader
    )

    # 6. Structured pruning + dynamic quantization
    print("\nCreating pruned + dynamic quantized model...")

    pruned_dynamic = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(pruned),
        {nn.Linear},
        dtype=torch.qint8
    )

    pruned_dynamic.eval()

    # 7. Distillation + dynamic quantization
    print("Creating distilled + dynamic quantized model...")

    distilled_dynamic = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(distilled),
        {nn.Linear},
        dtype=torch.qint8
    )

    distilled_dynamic.eval()

    # All seven models.
    models = {
        "Baseline": baseline,
        "Structured Pruned": pruned,
        "Distilled": distilled,
        "Dynamic Quantized": dynamic_quantized,
        "Static Quantized": static_quantized,
        "Pruned + Dynamic Quantized": pruned_dynamic,
        "Distilled + Dynamic Quantized": distilled_dynamic
    }

    # ==================================================
    # EVALUATE MODELS
    # ==================================================

    results = []

    print("\nEVALUATING MODELS")
    print("=" * 65)

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        accuracy = evaluate(model, test_loader)
        latency = measure_latency(model)

        filename = (
            "task5_"
            + name.lower().replace(" + ", "_").replace(" ", "_")
            + ".pth"
        )

        size = save_model_and_get_size(
            model,
            filename
        )

        results.append({
            "model": name,
            "accuracy_percent": round(accuracy, 4),
            "size_mb": round(size, 4),
            "latency_ms": round(latency, 4)
        })

        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Size: {size:.4f} MB")
        print(f"Latency: {latency:.4f} ms")

    # ==================================================
    # SAVE RESULTS TO CSV
    # ==================================================

    csv_path = os.path.join(
        RESULTS_DIR,
        "task5_comparison.csv"
    )

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "accuracy_percent",
                "size_mb",
                "latency_ms"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # ==================================================
    # ACCURACY VS LATENCY PLOT
    # ==================================================

    plt.figure(figsize=(11, 6))

    for result in results:

        plt.scatter(
            result["latency_ms"],
            result["accuracy_percent"]
        )

        plt.annotate(
            result["model"],
            (
                result["latency_ms"],
                result["accuracy_percent"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    plt.xlabel("Inference Latency (ms)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Model Accuracy vs Inference Latency")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(PLOTS_DIR, "accuracy_vs_latency.png"),
        dpi=300
    )

    plt.close()

    # ==================================================
    # ACCURACY VS MODEL SIZE PLOT
    # ==================================================

    plt.figure(figsize=(11, 6))

    for result in results:

        plt.scatter(
            result["size_mb"],
            result["accuracy_percent"]
        )

        plt.annotate(
            result["model"],
            (
                result["size_mb"],
                result["accuracy_percent"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    plt.xlabel("Model Size (MB)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Model Accuracy vs Model Size")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(PLOTS_DIR, "accuracy_vs_size.png"),
        dpi=300
    )

    plt.close()

    # ==================================================
    # FINAL COMPARISON TABLE
    # ==================================================

    print("\nFINAL COMPARISON")
    print("=" * 85)

    print(
        f"{'Model':32s}"
        f"{'Accuracy (%)':>15s}"
        f"{'Size (MB)':>13s}"
        f"{'Latency (ms)':>16s}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['model']:32s}"
            f"{result['accuracy_percent']:>15.2f}"
            f"{result['size_mb']:>13.4f}"
            f"{result['latency_ms']:>16.4f}"
        )

    print("\nTASK 5 COMPLETED")
    print("CSV:", csv_path)
    print("Plots:", PLOTS_DIR)
    print("Checkpoints:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
