import time
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
from common import RESULTS, seed_everything, load_model, get_sample, WARMUP, REPETITIONS, environment_info, save_json

def main():
    seed_everything()
    model = load_model()
    x, label = get_sample()

    with torch.inference_mode():
        cold_start = time.perf_counter()
        _ = model(x)
        cold_ms = (time.perf_counter() - cold_start) * 1000

        for _ in range(WARMUP):
            _ = model(x)

        samples_ms = []
        for _ in range(REPETITIONS):
            start = time.perf_counter()
            _ = model(x)
            samples_ms.append((time.perf_counter() - start) * 1000)

    values = np.asarray(samples_ms)
    summary = {
        "workload": "single-sample Fashion-MNIST inference",
        "label_of_test_image_0": label,
        "cold_first_call_ms": float(cold_ms),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1)),
        "warmup": WARMUP,
        "repetitions": REPETITIONS,
        "environment": environment_info(),
    }
    with (RESULTS / "latency_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "latency_ms"])
        writer.writerows(enumerate(samples_ms, start=1))
    save_json(RESULTS / "latency_summary.json", summary)

    plt.figure()
    plt.hist(values, bins=20, edgecolor="black")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Fashion-MNIST single-sample inference latency")
    plt.tight_layout()
    plt.savefig(RESULTS / "latency_histogram.png", dpi=160)
    plt.close()

    print("Single-sample latency results")
    for key in ["cold_first_call_ms", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms"]:
        print(f"{key}: {summary[key]:.4f}")
    print("Saved latency_samples.csv, latency_summary.json and latency_histogram.png")

if __name__ == "__main__":
    main()
