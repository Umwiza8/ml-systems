
from locust import HttpUser, task, between


# Create a valid 28x28 grayscale image.
TEST_IMAGE = {
    "image": [
        [
            [0.0 for _ in range(28)]
            for _ in range(28)
        ]
    ]
}


class FashionMNISTUser(HttpUser):

    # Wait between requests.
    wait_time = between(0.1, 0.5)

    @task
    def predict_image(self):
        self.client.post(
            "/predict",
            json=TEST_IMAGE,
            name="/predict",
        )
