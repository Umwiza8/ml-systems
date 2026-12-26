from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REFERENCE_PATH = DATA_DIR / "reference_pixels.npy"


def create_reference_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = FashionMNIST(
        root="./lab08/data",
        train=True,
        download=True,
        transform=ToTensor(),
    )

    # Use the first 100 training images as the reference.
    images = []

    for index in range(100):
        image, _ = dataset[index]
        images.append(image.numpy().flatten())

    reference = np.concatenate(images)

    np.save(REFERENCE_PATH, reference)

    print(f"Reference data saved to: {REFERENCE_PATH}")
    print(f"Number of reference pixel values: {len(reference)}")


if __name__ == "__main__":
    create_reference_data()