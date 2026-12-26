import sys
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAB03_SRC = PROJECT_ROOT / "lab03" / "src"
sys.path.insert(0, str(LAB03_SRC))

from models import CNN


# Configuration
CHECKPOINT_PATH = PROJECT_ROOT / "lab06" / "checkpoints" / "cnn_checkpoint.pt"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "lab11" / "results" / "corruption"

BATCH_SIZE = 128
MEAN = 0.2860
STD = 0.3530
DEVICE = torch.device("cpu")


def load_model():
    model = CNN().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def load_test_data():
    dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )


def apply_corruption(images, corruption_type, severity):
    """
    Apply corruption to images in the original [0, 1] pixel range.
    """

    if corruption_type == "noise":
        if severity == 0:
            return images

        noise = torch.randn_like(images) * severity
        return torch.clamp(images + noise, 0.0, 1.0)

    elif corruption_type == "blur":
        if severity == 0:
            return images

        return TF.gaussian_blur(
            images,
            kernel_size=[5, 5],
            sigma=[severity, severity],
        )

    elif corruption_type == "brightness":
        return torch.clamp(images * severity, 0.0, 1.0)

    else:
        raise ValueError(f"Unknown corruption type: {corruption_type}")


def evaluate_accuracy(model, data_loader, corruption_type, severity):
    correct = 0
    total = 0

    # Reset the random seed for reproducible noise experiments.
    if corruption_type == "noise":
        torch.manual_seed(42)

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            corrupted_images = apply_corruption(
                images,
                corruption_type,
                severity,
            )

            # Normalize only after applying corruption.
            normalized_images = (corrupted_images - MEAN) / STD

            outputs = model(normalized_images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def run_experiment(model, data_loader, name, severities):
    results = []

    print(f"\nTesting {name}...")

    for severity in severities:
        accuracy = evaluate_accuracy(
            model,
            data_loader,
            name,
            severity,
        )

        results.append({
            "corruption": name,
            "severity": severity,
            "accuracy": accuracy,
        })

        print(f"Severity: {severity:<5} | Accuracy: {accuracy:.2f}%")

    return results


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "corruption_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["corruption", "severity", "accuracy"],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {csv_path}")


def create_plots(results):
    for corruption in ["noise", "blur", "brightness"]:
        selected = [
            result for result in results
            if result["corruption"] == corruption
        ]

        severities = [item["severity"] for item in selected]
        accuracies = [item["accuracy"] for item in selected]

        plt.figure(figsize=(7, 5))
        plt.plot(severities, accuracies, marker="o")
        plt.xlabel("Corruption severity")
        plt.ylabel("Accuracy (%)")
        plt.title(f"Model Accuracy under {corruption.title()}")
        plt.grid(True)

        plot_path = RESULTS_DIR / f"{corruption}_accuracy.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Plot saved to: {plot_path}")


def main():
    print("Loading trained CNN...")
    model = load_model()

    print("Loading Fashion-MNIST test data...")
    test_loader = load_test_data()

    all_results = []

    experiments = {
        "noise": [0, 0.05, 0.1, 0.2],
        "blur": [0, 1, 2],
        "brightness": [0.5, 0.75, 1, 1.25, 1.5],
    }

    for name, severities in experiments.items():
        results = run_experiment(
            model,
            test_loader,
            name,
            severities,
        )
        all_results.extend(results)

    save_results(all_results)
    create_plots(all_results)

    print("\nCorruption experiments completed!")


if __name__ == "__main__":
    main()