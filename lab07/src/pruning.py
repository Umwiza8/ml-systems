
import csv
import os
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import OversizedCNN, count_parameters


SEED = 42
BATCH_SIZE = 128
FINE_TUNE_EPOCHS = 3
LEARNING_RATE = 0.0001

SPARSITY_LEVELS = [0, 0.25, 0.50, 0.75, 0.90, 0.95]

DEVICE = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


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

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


def get_prunable_layers(model):

    return [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]


def apply_global_pruning(model, amount):

    layers = get_prunable_layers(model)

    if amount > 0:

        prune.global_unstructured(
            layers,
            pruning_method=prune.L1Unstructured,
            amount=amount
        )


def apply_layerwise_pruning(model, amount):

    layers = get_prunable_layers(model)

    if amount > 0:

        for module, parameter_name in layers:

            prune.l1_unstructured(
                module,
                name=parameter_name,
                amount=amount
            )


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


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


def calculate_sparsity(model):

    total_weights = 0
    zero_weights = 0

    for module, _ in get_prunable_layers(model):

        weights = module.weight.detach()

        total_weights += weights.numel()
        zero_weights += torch.count_nonzero(weights == 0).item()

    return 100.0 * zero_weights / total_weights


def save_pruned_model(model, path):

    for module, parameter_name in get_prunable_layers(model):

        if hasattr(module, parameter_name + "_orig"):

            prune.remove(module, parameter_name)

    torch.save(model.state_dict(), path)

    return os.path.getsize(path) / (1024 ** 2)


def run_experiment(
    pruning_type,
    amount,
    model,
    train_loader,
    test_loader
):

    model.load_state_dict(
        torch.load(
            os.path.join(CHECKPOINT_DIR, "baseline_cnn.pth"),
            map_location=DEVICE,
            weights_only=True
        )
    )

    if pruning_type == "global":
        apply_global_pruning(model, amount)

    elif pruning_type == "layerwise":
        apply_layerwise_pruning(model, amount)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n" + "=" * 65)
    print(
        f"{pruning_type.upper()} PRUNING | "
        f"Target sparsity: {amount * 100:.0f}%"
    )
    print("=" * 65)

    for epoch in range(FINE_TUNE_EPOCHS):

        loss, accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        print(
            f"Fine-tuning Epoch {epoch + 1}/{FINE_TUNE_EPOCHS} | "
            f"Loss: {loss:.4f} | Accuracy: {accuracy:.2f}%"
        )

    test_accuracy = evaluate(model, test_loader)

    actual_sparsity = calculate_sparsity(model)

    filename = f"{pruning_type}_{int(amount * 100)}.pth"

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR, filename
    )

    model_size = save_pruned_model(model, checkpoint_path)

    results = {
        "pruning_type": pruning_type,
        "target_sparsity": amount * 100,
        "actual_sparsity": actual_sparsity,
        "test_accuracy": test_accuracy,
        "parameters": count_parameters(model),
        "model_size_mb": model_size,
        "fine_tune_epochs": FINE_TUNE_EPOCHS
    }

    print("\nExperiment results:")
    for key, value in results.items():
        print(f"{key}: {value}")

    return results


def main():

    set_seed()

    print("MAGNITUDE PRUNING EXPERIMENT")
    print("=" * 65)

    train_loader, test_loader = prepare_data()

    model = OversizedCNN().to(DEVICE)

    all_results = []

    for pruning_type in ["global", "layerwise"]:

        for amount in SPARSITY_LEVELS:

            set_seed()

            results = run_experiment(
                pruning_type,
                amount,
                model,
                train_loader,
                test_loader
            )

            all_results.append(results)

    results_path = os.path.join(
        RESULTS_DIR, "magnitude_pruning_results.csv"
    )

    with open(results_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n" + "=" * 65)
    print("MAGNITUDE PRUNING COMPLETED")
    print("=" * 65)
    print("Results saved:", results_path)


if __name__ == "__main__":
    main()
