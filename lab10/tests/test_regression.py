
import numpy as np

from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from app.model import FashionMNISTModel


ACCURACY_THRESHOLD = 0.8973
NUM_TEST_IMAGES = 1000


def test_model_accuracy_on_fixed_1000_images():

    dataset = FashionMNIST(
        root="./lab08/data",
        train=False,
        download=True,
        transform=ToTensor(),
    )

    model = FashionMNISTModel()
    correct = 0

    for index in range(NUM_TEST_IMAGES):
        image, label = dataset[index]

        image_array = image.numpy().astype(np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        probabilities = model.predict(image_array)[0]

        predicted_class = int(np.argmax(probabilities))

        if predicted_class == label:
            correct += 1

    accuracy = correct / NUM_TEST_IMAGES

    print(f"\nRegression accuracy: {accuracy * 100:.2f}%")
    print(f"Required accuracy: {ACCURACY_THRESHOLD * 100:.2f}%")

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Accuracy {accuracy * 100:.2f}% is below "
        f"the required {ACCURACY_THRESHOLD * 100:.2f}%"
    )
