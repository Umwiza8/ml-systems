
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.abspath("lab07/src"))

from models import OversizedCNN


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "..", "lab07", "checkpoints", "baseline_cnn.pth"
)
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


def quantize_tensor(weights, bits, per_channel=False):

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax

    if per_channel:
        max_values = weights.abs().amax(dim=(1, 2, 3), keepdim=True)
    else:
        max_values = weights.abs().max()

    scale = max_values / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    quantized = torch.round(weights / scale).clamp(qmin, qmax)
    reconstructed = quantized * scale

    mse = torch.mean((weights - reconstructed) ** 2).item()
    mae = torch.mean(torch.abs(weights - reconstructed)).item()
    max_error = torch.max(torch.abs(weights - reconstructed)).item()

    return {
        "mse": mse,
        "mae": mae,
        "max_error": max_error,
        "reconstructed": reconstructed,
        "scale": scale
    }


def main():

    torch.manual_seed(42)

    model = OversizedCNN()

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    weights = model.features[0].weight.detach().clone()

    print("MANUAL WEIGHT QUANTIZATION")
    print("=" * 60)
    print("Tensor:", "features.0.weight")
    print("Weight shape:", tuple(weights.shape))
    print("Original minimum:", weights.min().item())
    print("Original maximum:", weights.max().item())
    print()

    results = []

    for bits in [8, 4, 2]:

        for method in ["per_tensor", "per_channel"]:

            result = quantize_tensor(
                weights,
                bits,
                per_channel=(method == "per_channel")
            )

            results.append({
                "bits": bits,
                "method": method,
                "mse": result["mse"],
                "mae": result["mae"],
                "max_error": result["max_error"],
                "scale_count": result["scale"].numel()
            })

            print(
                f"{bits}-bit | {method} | "
                f"MSE: {result['mse']:.10f} | "
                f"MAE: {result['mae']:.8f} | "
                f"Max error: {result['max_error']:.8f}"
            )

    output_path = os.path.join(
        RESULTS_DIR, "manual_quantization_results.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("Results saved to:", output_path)
    print("Manual quantization completed.")


if __name__ == "__main__":
    main()

