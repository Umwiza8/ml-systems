
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_valid_image():
    return {
        "image": [
            [
                [0.0 for _ in range(28)]
                for _ in range(28)
            ]
        ]
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint(client):
    response = client.post(
        "/predict",
        json=create_valid_image(),
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["predicted_class"] <= 9
    assert result["class_name"] in [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]

    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["probabilities"]) == 10
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-5)


def test_invalid_pixel_returns_400(client):
    image = create_valid_image()
    image["image"][0][0][0] = 1.5

    response = client.post("/predict", json=image)

    assert response.status_code == 400


def test_invalid_image_dimensions_return_400(client):
    response = client.post(
        "/predict",
        json={"image": []},
    )

    assert response.status_code == 400
