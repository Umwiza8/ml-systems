
import pytest

from app.schemas import PredictionRequest


def create_valid_image():
    return {
        "image": [
            [
                [0.5 for _ in range(28)]
                for _ in range(28)
            ]
        ]
    }


def test_valid_image_is_accepted():
    request = PredictionRequest(**create_valid_image())

    assert len(request.image) == 1
    assert len(request.image[0]) == 28
    assert len(request.image[0][0]) == 28


def test_invalid_channel_count_is_rejected():
    with pytest.raises(ValueError):
        PredictionRequest(image=[])


def test_invalid_image_height_is_rejected():
    with pytest.raises(ValueError):
        PredictionRequest(image=[[[0.5] * 28 for _ in range(27)]])


def test_invalid_image_width_is_rejected():
    with pytest.raises(ValueError):
        PredictionRequest(image=[[[0.5] * 27 for _ in range(28)]])


def test_pixel_value_above_one_is_rejected():
    image = create_valid_image()
    image["image"][0][0][0] = 1.5

    with pytest.raises(ValueError):
        PredictionRequest(**image)


def test_negative_pixel_value_is_rejected():
    image = create_valid_image()
    image["image"][0][0][0] = -0.5

    with pytest.raises(ValueError):
        PredictionRequest(**image)
