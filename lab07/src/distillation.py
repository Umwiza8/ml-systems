
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import OversizedCNN, count_parameters


SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

TEMPERATURE = 4.0
ALPHA = 0.5

DEVICE = torch.device("cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 24),
            nn.ReLU(),
            nn.Linear(24, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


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

    return train_dataset, test_dataset


def create_train_loader(dataset):
    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )


def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def train_student(
    student,
    train_loader,
    test_loader,
    teacher=None,
    use_distillation=False
):
    optimizer = optim.Adam(
        student.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()
    history = []

    if teacher is not None:
        teacher.eval()

    for epoch in range(EPOCHS):
        student.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            student_outputs = student(images)
            classification_loss = criterion(student_outputs, labels)

            if use_distillation:
                with torch.no_grad():
                    teacher_outputs = teacher(images)

                student_log_probabilities = F.log_softmax(
                    student_outputs / TEMPERATURE,
                    dim=1
                )

                teacher_probabilities = F.softmax(
                    teacher_outputs / TEMPERATURE,
                    dim=1
                )

                distillation_loss = F.kl_div(
                    student_log_probabilities,
                    teacher_probabilities,
                    reduction="batchmean"
                ) * (TEMPERATURE ** 2)

                loss = (
                    ALPHA * classification_loss
                    + (1.0 - ALPHA) * distillation_loss
                )
            else:
                loss = classification_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = student_outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = 100.0 * correct / total

        test_loss, test_accuracy = evaluate(student, test_loader)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.2f}%"
        )

    return history


def measure_latency(model):
    model.eval()
    sample = torch.randn(1, 1, 28, 28, device=DEVICE)

    with torch.inference_mode():
        for _ in range(20):
            model(sample)

        start = time.perf_counter()

        for _ in range(100):
            model(sample)

        elapsed = time.perf_counter() - start

    return (elapsed / 100) * 1000


def run_experiment(
    name,
    train_dataset,
    test_loader,
    teacher=None,
    use_distillation=False
):
    print("\n" + "=" * 60)
    print(f"TRAINING: {name.upper()}")
    print("=" * 60)

    set_seed(SEED)

    student = StudentCNN().to(DEVICE)
    train_loader = create_train_loader(train_dataset)

    history = train_student(
        student,
        train_loader,
        test_loader,
        teacher=teacher,
        use_distillation=use_distillation
    )

    test_loss, test_accuracy = evaluate(student, test_loader)

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{name}.pth"
    )

    torch.save(student.state_dict(), checkpoint_path)

    model_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
    parameters = count_parameters(student)
    latency = measure_latency(student)

    result = {
        "model": name,
        "parameters": parameters,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "model_size_mb": model_size_mb,
        "inference_latency_ms": latency,
        "distillation_used": use_distillation,
        "temperature": TEMPERATURE if use_distillation else 0,
        "alpha": ALPHA if use_distillation else 0
    }

    print("\nFINAL RESULTS")

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    history_path = os.path.join(
        RESULTS_DIR,
        f"{name}_history.csv"
    )

    with open(history_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    return result


def main():
    print("KNOWLEDGE DISTILLATION EXPERIMENT")
    print("=" * 60)

    set_seed(SEED)

    train_dataset, test_dataset = prepare_data()

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    teacher_path = os.path.join(
        CHECKPOINT_DIR,
        "baseline_cnn.pth"
    )

    teacher = OversizedCNN().to(DEVICE)

    teacher_state = torch.load(
        teacher_path,
        map_location=DEVICE,
        weights_only=True
    )

    teacher.load_state_dict(teacher_state)
    teacher.eval()

    teacher_loss, teacher_accuracy = evaluate(
        teacher,
        test_loader
    )

    print("\nTEACHER MODEL")
    print(f"Parameters: {count_parameters(teacher)}")
    print(f"Test accuracy: {teacher_accuracy:.2f}%")

    plain_result = run_experiment(
        "student_plain",
        train_dataset,
        test_loader,
        use_distillation=False
    )

    distilled_result = run_experiment(
        "student_distilled",
        train_dataset,
        test_loader,
        teacher=teacher,
        use_distillation=True
    )

    results = [plain_result, distilled_result]

    csv_path = os.path.join(
        RESULTS_DIR,
        "distillation_results.csv"
    )

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("KNOWLEDGE DISTILLATION COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    main()
