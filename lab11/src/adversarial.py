
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAB03_SRC = PROJECT_ROOT / "lab03" / "src"
sys.path.insert(0, str(LAB03_SRC))

from models import CNN


# Configuration
CHECKPOINT_PATH = PROJECT_ROOT / "lab06" / "checkpoints" / "cnn_checkpoint.pt"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "lab11" / "results" / "adversarial"

DEVICE = torch.device("cpu")
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.0005

MEAN = 0.2860
STD = 0.3530

EPSILONS = [0, 0.01, 0.02, 0.05, 0.1]
TRAIN_EPSILON = 0.03


def normalize(images):
    return (images - MEAN) / STD


def load_datasets():
    transform = transforms.ToTensor()

    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    train_subset, _ = random_split(
        train_dataset,
        [55000, 5000],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader


def load_model(checkpoint_path):
    model = CNN().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def fgsm_attack(model, images, labels, epsilon):
    """
    Generate FGSM examples in the original [0, 1] pixel range.
    """

    images = images.detach().clone().requires_grad_(True)

    outputs = model(normalize(images))
    loss = nn.CrossEntropyLoss()(outputs, labels)

    input_gradients = torch.autograd.grad(
        loss,
        images,
    )[0]

    adversarial_images = (
        images + epsilon * input_gradients.sign()
    )

    return torch.clamp(adversarial_images.detach(), 0.0, 1.0)


def evaluate_accuracy(model, data_loader, epsilon):
    model.eval()

    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if epsilon > 0:
            images = fgsm_attack(
                model,
                images,
                labels,
                epsilon,
            )

        with torch.no_grad():
            outputs = model(normalize(images))

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


def adversarial_train(model, train_loader):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Generate adversarial examples from half the batch.
            half = images.size(0) // 2

            clean_images = images[:half]
            clean_labels = labels[:half]

            attack_images = images[half:]
            attack_labels = labels[half:]

            adversarial_images = fgsm_attack(
                model,
                attack_images,
                attack_labels,
                TRAIN_EPSILON,
            )

            # Combine 50% clean and 50% adversarial examples.
            combined_images = torch.cat(
                [clean_images, adversarial_images],
                dim=0,
            )

            combined_labels = torch.cat(
                [clean_labels, attack_labels],
                dim=0,
            )

            optimizer.zero_grad()

            outputs = model(normalize(combined_images))
            loss = criterion(outputs, combined_labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * combined_images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == combined_labels).sum().item()
            total += combined_labels.size(0)

        average_loss = total_loss / total
        accuracy = 100.0 * correct / total

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Training accuracy: {accuracy:.2f}%"
        )

    return model


def save_checkpoint(model):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / "adversarial_trained_checkpoint.pt"

    torch.save(
        {"model_state_dict": model.state_dict()},
        path,
    )

    print(f"\nAdversarial checkpoint saved: {path}")


def run_evaluation(model, test_loader, model_name):
    results = []

    print(f"\nEvaluating {model_name}...")

    for epsilon in EPSILONS:
        accuracy = evaluate_accuracy(
            model,
            test_loader,
            epsilon,
        )

        results.append({
            "model": model_name,
            "epsilon": epsilon,
            "accuracy": accuracy,
        })

        print(
            f"Epsilon: {epsilon:<5} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    return results


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "fgsm_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["model", "epsilon", "accuracy"],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {csv_path}")


def create_plot(results):
    plt.figure(figsize=(8, 5))

    for model_name in ["original", "adversarial_trained"]:
        selected = [
            item for item in results
            if item["model"] == model_name
        ]

        epsilons = [item["epsilon"] for item in selected]
        accuracies = [item["accuracy"] for item in selected]

        plt.plot(
            epsilons,
            accuracies,
            marker="o",
            label=model_name,
        )

    plt.xlabel("FGSM epsilon")
    plt.ylabel("Accuracy (%)")
    plt.title("Clean and Adversarial Accuracy")
    plt.legend()
    plt.grid(True)

    plot_path = RESULTS_DIR / "fgsm_accuracy_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Plot saved to: {plot_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Fashion-MNIST datasets...")
    train_loader, test_loader = load_datasets()

    print("\nLoading original CNN checkpoint...")
    original_model = load_model(CHECKPOINT_PATH)

    # Evaluate the original model first.
    original_results = run_evaluation(
        original_model,
        test_loader,
        "original",
    )

    # Start adversarial training from the original checkpoint.
    print("\nStarting adversarial training...")
    adversarial_model = load_model(CHECKPOINT_PATH)

    adversarial_model = adversarial_train(
        adversarial_model,
        train_loader,
    )

    save_checkpoint(adversarial_model)

    # Evaluate the adversarially trained model.
    adversarial_results = run_evaluation(
        adversarial_model,
        test_loader,
        "adversarial_trained",
    )

    all_results = original_results + adversarial_results

    save_results(all_results)
    create_plot(all_results)

    print("\nFGSM experiments completed!")


if __name__ == "__main__":
    main()
