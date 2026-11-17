
import csv
import os
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import OversizedCNN, count_parameters


SEED = 42
BATCH_SIZE = 128
EPOCHS = 3
LEARNING_RATE = 0.0001

REMOVAL_RATES = [0.10, 0.25, 0.50]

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


class CompactCNN(nn.Module):

    def __init__(self, channels):

        super().__init__()

        c1, c2, c3, c4 = channels

        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(c3, c4, 3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def select_filters(weight, removal_rate):

    norms = torch.norm(weight, p=2, dim=(1, 2, 3))

    keep_count = max(
        1,
        round(weight.shape[0] * (1 - removal_rate))
    )

    indices = torch.topk(
        norms,
        k=keep_count,
        largest=True
    ).indices.sort().values

    return indices


def build_compact_model(original, removal_rate):

    original_convs = [
        module
        for module in original.features
        if isinstance(module, nn.Conv2d)
    ]

    original_linear = original.classifier[1]
    original_output = original.classifier[3]

    kept_indices = []

    for conv in original_convs:
        kept_indices.append(
            select_filters(conv.weight.detach(), removal_rate)
        )

    channels = [len(indices) for indices in kept_indices]

    compact = CompactCNN(channels)

    compact_convs = [
        module
        for module in compact.features
        if isinstance(module, nn.Conv2d)
    ]

    previous_indices = torch.tensor([0])

    with torch.no_grad():

        for old_conv, new_conv, output_indices in zip(
            original_convs,
            compact_convs,
            kept_indices
        ):

            if old_conv.in_channels == 1:
                input_indices = torch.tensor([0])
            else:
                input_indices = previous_indices

            new_conv.weight.copy_(
                old_conv.weight[output_indices][:, input_indices]
            )

            new_conv.bias.copy_(
                old_conv.bias[output_indices]
            )

            previous_indices = output_indices

        final_indices = kept_indices[-1]

        feature_indices = torch.cat([
            torch.arange(index * 49, (index + 1) * 49)
            for index in final_indices.tolist()
        ])

        compact.classifier[1].weight.copy_(
            original_linear.weight[:, feature_indices]
        )

        compact.classifier[1].bias.copy_(
            original_linear.bias
        )

        compact.classifier[3].weight.copy_(
            original_output.weight
        )

        compact.classifier[3].bias.copy_(
            original_output.bias
        )

    return compact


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

    return running_loss / total, 100 * correct / total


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

    return 100 * correct / total


def measure_latency(model):

    model.eval()

    sample = torch.randn(1, 1, 28, 28)

    with torch.inference_mode():

        for _ in range(20):
            model(sample)

        iterations = 100

        start = time.perf_counter()

        for _ in range(iterations):
            model(sample)

        end = time.perf_counter()

    return (end - start) * 1000 / iterations


def run_experiment(
    original,
    removal_rate,
    train_loader,
    test_loader
):

    model = build_compact_model(
        original,
        removal_rate
    ).to(DEVICE)

    print("\n" + "=" * 60)
    print(f"STRUCTURED PRUNING: {removal_rate * 100:.0f}% FILTER REMOVAL")
    print("=" * 60)

    print("Channels:", [
        module.out_channels
        for module in model.features
        if isinstance(module, nn.Conv2d)
    ])

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):

        loss, accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {loss:.4f} | Accuracy: {accuracy:.2f}%"
        )

    test_accuracy = evaluate(model, test_loader)

    latency = measure_latency(model)

    parameters = count_parameters(model)

    checkpoint_name = (
        f"structured_{int(removal_rate * 100)}.pth"
    )

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        checkpoint_name
    )

    torch.save(model.state_dict(), checkpoint_path)

    size_mb = os.path.getsize(checkpoint_path) / (1024 ** 2)

    results = {
        "filter_removal_percent": removal_rate * 100,
        "test_accuracy": test_accuracy,
        "parameters": parameters,
        "parameter_reduction_percent": (
            1 - parameters / count_parameters(original)
        ) * 100,
        "model_size_mb": size_mb,
        "inference_latency_ms": latency,
        "training_epochs": EPOCHS
    }

    print("\nRESULTS")

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


def main():

    set_seed()

    print("STRUCTURED PRUNING EXPERIMENT")
    print("=" * 60)

    train_loader, test_loader = prepare_data()

    original = OversizedCNN().to(DEVICE)

    baseline_path = os.path.join(
        CHECKPOINT_DIR,
        "baseline_cnn.pth"
    )

    original.load_state_dict(
        torch.load(
            baseline_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    original.eval()

    results = []

    for removal_rate in REMOVAL_RATES:

        result = run_experiment(
            original,
            removal_rate,
            train_loader,
            test_loader
        )

        results.append(result)

    results_path = os.path.join(
        RESULTS_DIR,
        "structured_pruning_results.csv"
    )

    with open(results_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("STRUCTURED PRUNING COMPLETED")
    print("=" * 60)
    print("Results saved:", results_path)


if __name__ == "__main__":
    main()
