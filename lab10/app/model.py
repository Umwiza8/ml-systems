
from pathlib import Path

import numpy as np
import onnxruntime as ort


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "lab08"
    / "checkpoints"
    / "baseline_cnn.onnx"
)


class FashionMNISTModel:

    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.float32)

        if image.shape != (1, 1, 28, 28):
            raise ValueError(
                "Expected input shape (1, 1, 28, 28)"
            )

        if not np.all(np.isfinite(image)):
            raise ValueError("Image contains invalid values")

        if np.any(image < 0.0) or np.any(image > 1.0):
            raise ValueError("Pixel values must be between 0 and 1")

        # Match the preprocessing used during Lab 7 training.
        image = (image - 0.5) / 0.5

        logits = self.session.run(
            None,
            {self.input_name: image},
        )[0]

        # Convert model logits into probabilities.
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(logits)

        probabilities = exp_values / np.sum(
            exp_values,
            axis=1,
            keepdims=True,
        )

        return probabilities
