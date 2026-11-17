
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import OversizedCNN, count_parameters


SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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

    epoch_loss = running_loss / total
    accuracy = 100.0 * correct / total

    return epoch_loss, accuracy


def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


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


def main():

    set_seed(SEED)

    print("BASELINE CNN TRAINING")
    print("=" * 60)
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    train_loader, test_loader = prepare_data()

    model = OversizedCNN().to(DEVICE)

    parameters = count_parameters(model)

    print("Total parameters:", parameters)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    training_start = time.perf_counter()

    for epoch in range(EPOCHS):

        epoch_start = time.perf_counter()

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        test_loss, test_accuracy = evaluate(
            model, test_loader, criterion
        )

        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "epoch_time_seconds": epoch_time
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.2f}% | "
            f"Time: {epoch_time:.2f}s"
        )

    total_training_time = time.perf_counter() - training_start

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR, "baseline_cnn.pth"
    )

    torch.save(model.state_dict(), checkpoint_path)

    model_size_mb = os.path.getsize(checkpoint_path) / (1024 ** 2)

    latency_ms = measure_latency(model)

    final_test_loss, final_test_accuracy = evaluate(
        model, test_loader, criterion
    )

    history_path = os.path.join(
        RESULTS_DIR, "baseline_history.csv"
    )

    with open(history_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "model": "OversizedCNN",
        "parameters": parameters,
        "test_accuracy": final_test_accuracy,
        "test_loss": final_test_loss,
        "model_size_mb": model_size_mb,
        "inference_latency_ms": latency_ms,
        "training_time_seconds": total_training_time,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED
    }

    metrics_path = os.path.join(
        RESULTS_DIR, "baseline_metrics.csv"
    )

    with open(metrics_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=metrics.keys()
        )

        writer.writeheader()
        writer.writerow(metrics)

    print("\nBASELINE RESULTS")
    print("=" * 60)
    print("Parameters:", parameters)
    print(f"Test accuracy: {final_test_accuracy:.2f}%")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Inference latency: {latency_ms:.4f} ms")
    print(f"Training time: {total_training_time:.2f} seconds")

    print("\nSaved files:")
    print(checkpoint_path)
    print(history_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
