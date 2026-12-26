import numpy as np

from app.monitoring import (
    detect_drift,
    check_input_drift,
    record_image_for_drift,
    monitor_recent_drift,
    RECENT_IMAGES,
)


def test_no_drift_is_detected_for_similar_data():
    np.random.seed(42)

    reference = np.random.normal(0.5, 0.15, 1000)
    recent = np.random.normal(0.5, 0.15, 1000)

    result = detect_drift(reference, recent)

    assert result["drift_detected"] is False


def test_drift_is_detected_for_shifted_data():
    np.random.seed(42)

    reference = np.random.normal(0.3, 0.1, 1000)
    recent = np.random.normal(0.6, 0.1, 1000)

    result = detect_drift(reference, recent)

    assert result["drift_detected"] is True
    assert result["p_value"] < 0.01


def test_reference_data_detects_shifted_images():
    reference = np.load(
        "lab10/data/reference_pixels.npy"
    )

    shifted = np.clip(
        reference + 0.2,
        0.0,
        1.0,
    )

    result = check_input_drift(shifted)

    assert result["drift_detected"] is True


def test_monitor_collects_images_before_drift_check():
    RECENT_IMAGES.clear()

    image = np.zeros((1, 1, 28, 28), dtype=np.float32)

    for _ in range(5):
        record_image_for_drift(image)

    result = monitor_recent_drift()

    assert result["status"] == "collecting_data"
    assert result["images_collected"] == 5

    RECENT_IMAGES.clear()


def test_monitor_checks_drift_after_20_images():
    RECENT_IMAGES.clear()

    image = np.zeros((1, 1, 28, 28), dtype=np.float32)

    for _ in range(20):
        record_image_for_drift(image)

    result = monitor_recent_drift()

    assert result["images_collected"] == 20
    assert result["status"] == "drift_detected"

    RECENT_IMAGES.clear()