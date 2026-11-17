
import csv
import os
import statistics
import time

import torch

from models import OversizedCNN


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

DEVICE = torch.device("cpu")
WARMUP_RUNS = 30
BENCHMARK_RUNS = 200
BENCHMARK_REPEATS = 3

os.makedirs(RESULTS_DIR, exist_ok=True)


def load_state_dict(path):
    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    return checkpoint


def save_sparse_encoding(state_dict, output_path):
    sparse_tensors = {}
    dense_tensors = {}

    for name, tensor in state_dict.items():
        tensor = tensor.detach().cpu().contiguous()

        if name.endswith(".weight") and tensor.ndim >= 2:
            flat_tensor = tensor.reshape(-1)
            nonzero_indices = torch.nonzero(
                flat_tensor,
                as_tuple=False
            ).squeeze(1)

            sparse_tensors[name] = {
                "shape": tuple(tensor.shape),
                "indices": nonzero_indices.to(torch.int32),
                "values": flat_tensor[nonzero_indices]
            }
        else:
            dense_tensors[name] = tensor

    sparse_package = {
        "format": "COO-style flattened sparse encoding",
        "sparse_tensors": sparse_tensors,
        "dense_tensors": dense_tensors
    }

    torch.save(sparse_package, output_path)

    return os.path.getsize(output_path)


def benchmark_latency(state_dict):
    model = OversizedCNN().to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    sample = torch.randn(1, 1, 28, 28, device=DEVICE)

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(sample)

        measurements = []

        for _ in range(BENCHMARK_REPEATS):
            start = time.perf_counter()

            for _ in range(BENCHMARK_RUNS):
                model(sample)

            elapsed = time.perf_counter() - start
            measurements.append(
                (elapsed / BENCHMARK_RUNS) * 1000
            )

    return statistics.median(measurements)


def main():
    print("DENSE VS SPARSE STORAGE AND LATENCY EXPERIMENT")
    print("=" * 60)

    model_names = {
        "baseline": "baseline_cnn.pth",
        "global_90": "global_90.pth",
        "layerwise_90": "layerwise_90.pth"
    }

    results = []

    for model_name, filename in model_names.items():
        print("\n" + "=" * 60)
        print(f"MODEL: {model_name.upper()}")
        print("=" * 60)

        checkpoint_path = os.path.join(CHECKPOINT_DIR, filename)

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        state_dict = load_state_dict(checkpoint_path)

        dense_size = os.path.getsize(checkpoint_path)

        sparse_filename = f"{model_name}_sparse_encoding.pth"
        sparse_path = os.path.join(CHECKPOINT_DIR, sparse_filename)

        sparse_size = save_sparse_encoding(
            state_dict,
            sparse_path
        )

        latency = benchmark_latency(state_dict)

        reduction = (
            (dense_size - sparse_size) / dense_size
        ) * 100

        result = {
            "model": model_name,
            "dense_size_mb": dense_size / (1024 * 1024),
            "sparse_size_mb": sparse_size / (1024 * 1024),
            "storage_reduction_percent": reduction,
            "inference_latency_ms": latency
        }

        results.append(result)

        for key, value in result.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    csv_path = os.path.join(
        RESULTS_DIR,
        "storage_latency_results.csv"
    )

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {csv_path}")
    print("\nSparse encoding files were saved in:")
    print(CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
