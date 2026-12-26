import hashlib
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


# File locations
BASE_DIR = Path(__file__).resolve().parents[1]

LOG_PATH = BASE_DIR / "logs" / "requests.jsonl"
REFERENCE_PATH = BASE_DIR / "data" / "reference_pixels.npy"

# Store the most recent 100 incoming images
RECENT_IMAGES = deque(maxlen=100)


def log_prediction(image, predicted_class, confidence, latency_ms):
    """Save information about each successful prediction."""

    image_array = np.asarray(image, dtype=np.float32)

    input_hash = hashlib.sha256(
        image_array.tobytes()
    ).hexdigest()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "predicted_class": int(predicted_class),
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def detect_drift(reference_values, recent_values):
    """Compare two pixel distributions using the KS statistical test."""

    reference_values = np.asarray(reference_values).flatten()
    recent_values = np.asarray(recent_values).flatten()

    statistic, p_value = ks_2samp(
        reference_values,
        recent_values,
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "drift_detected": bool(p_value < 0.01),
    }


def check_input_drift(recent_images):
    """Compare recent images against the training reference distribution."""

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Reference data not found: {REFERENCE_PATH}"
        )

    reference = np.load(REFERENCE_PATH)

    recent = np.asarray(
        recent_images,
        dtype=np.float32,
    ).flatten()

    return detect_drift(reference, recent)


def record_image_for_drift(image):
    """Keep the most recent 100 incoming images."""

    image_array = np.asarray(image, dtype=np.float32)

    RECENT_IMAGES.append(image_array.flatten())


def monitor_recent_drift():
    """Check recent incoming images for distribution drift."""

    if len(RECENT_IMAGES) < 20:
        return {
            "status": "collecting_data",
            "images_collected": len(RECENT_IMAGES),
            "images_required": 20,
        }

    recent_images = np.concatenate(list(RECENT_IMAGES))

    result = check_input_drift(recent_images)

    return {
        "status": (
            "drift_detected"
            if result["drift_detected"]
            else "normal"
        ),
        "images_collected": len(RECENT_IMAGES),
        "p_value": result["p_value"],
        "statistic": result["statistic"],
        "drift_detected": result["drift_detected"],
    }