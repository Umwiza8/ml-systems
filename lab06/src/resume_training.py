
import csv
from pathlib import Path

import torch
import torch.nn as nn

from config import load_config
from data import load_data
from model import build_model
from engine import train_one_epoch, evaluate, save_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def save_history(history, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "validation_loss",
                "validation_accuracy",
            ],
        )

        writer.writeheader()
        writer.writerows(history)


def main():
    config_path = PROJECT_ROOT / "lab06" / "configs" / "config.yaml"
    config = load_config(config_path)

    seed = config["experiment"]["seed"]
    torch.manual_seed(seed)

    device = torch.device(config["experiment"]["device"])

    print("Loading Fashion-MNIST...")
    train_loader, validation_loader, test_loader = load_data(config)

    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = PROJECT_ROOT / "lab06" / "checkpoints"
    checkpoint_path = checkpoint_dir / "resume_demo_checkpoint.pt"

    results_dir = PROJECT_ROOT / "lab06" / "results"
    history_path = results_dir / "resume_training_history.csv"

    total_epochs = config["training"]["epochs"]
    interruption_epoch = 3

    if total_epochs <= interruption_epoch:
        raise ValueError("Training must have more than 3 epochs.")

    # PART 1: Start training from scratch

    print("\nPART 1: TRAINING BEFORE INTERRUPTION")
    print("=" * 55)

    model = build_model(config).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    history = []

    for epoch in range(1, interruption_epoch + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        epoch_results = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }

        history.append(epoch_results)

        print(
            f"Epoch {epoch}/{total_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Acc: {validation_accuracy:.2f}%"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            history,
            config,
            checkpoint_path,
        )

    print("\nSIMULATING TRAINING INTERRUPTION")
    print("Training stopped after epoch 3.")
    print("The checkpoint contains the saved training progress.")

    # PART 2: Simulate restarting the program

    print("\nPART 2: RELOADING THE CHECKPOINT")
    print("=" * 55)

    model = build_model(config).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    history = checkpoint["history"]
    completed_epoch = checkpoint["epoch"]

    torch.set_rng_state(checkpoint["torch_rng_state"])

    print(f"Checkpoint loaded successfully.")
    print(f"Last completed epoch: {completed_epoch}")
    print(f"Resuming from epoch: {completed_epoch + 1}")

    # PART 3: Continue training

    print("\nPART 3: RESUMED TRAINING")
    print("=" * 55)

    for epoch in range(completed_epoch + 1, total_epochs + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        epoch_results = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }

        history.append(epoch_results)

        print(
            f"Epoch {epoch}/{total_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Acc: {validation_accuracy:.2f}%"
        )

        save_checkpoint(
            model,
            optimizer,
            epoch,
            history,
            config,
            checkpoint_path,
        )

    # PART 4: Final evaluation

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    save_history(history, history_path)

    print("\nFINAL RESULTS")
    print("=" * 55)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    print("\nCOMPLETE TRAINING HISTORY")

    for result in history:
        print(
            f"Epoch {result['epoch']}: "
            f"Train Loss={result['train_loss']:.4f}, "
            f"Val Loss={result['validation_loss']:.4f}, "
            f"Val Accuracy={result['validation_accuracy']:.2f}%"
        )

    print("\nCheckpoint:", checkpoint_path)
    print("History:", history_path)
    print("\nCheckpoint interruption and resumption completed!")


if __name__ == "__main__":
    main()
