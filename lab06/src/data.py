
import torch

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def load_data(config):
    dataset_config = config["dataset"]
    training_config = config["training"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (dataset_config["transform"]["mean"],),
            (dataset_config["transform"]["std"],)
        ),
    ])

    train_dataset = datasets.FashionMNIST(
        root=dataset_config["data_dir"],
        train=True,
        download=dataset_config["download"],
        transform=transform,
    )

    test_dataset = datasets.FashionMNIST(
        root=dataset_config["data_dir"],
        train=False,
        download=dataset_config["download"],
        transform=transform,
    )

    train_subset, validation_subset = random_split(
        train_dataset,
        [
            dataset_config["train_size"],
            dataset_config["validation_size"],
        ],
        generator=torch.Generator().manual_seed(
            dataset_config["split_seed"]
        ),
    )

    batch_size = training_config["batch_size"]
    num_workers = training_config["num_workers"]

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, validation_loader, test_loader


if __name__ == "__main__":
    from config import load_config

    config = load_config("lab06/configs/config.yaml")

    train_loader, validation_loader, test_loader = load_data(config)

    print("Dataset loaded successfully!")
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(validation_loader.dataset))
    print("Testing images:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
