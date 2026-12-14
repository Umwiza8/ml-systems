import time
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
from common import RESULTS, seed_everything, load_model, get_batch, WARMUP, REPETITIONS

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]

def main():
    seed_everything()
    model = load_model()
    data = get_batch(max(BATCH_SIZES))
    rows = []

    with torch.inference_mode():
        for batch_size in BATCH_SIZES:
            x = data[:batch_size]
            for _ in range(WARMUP):
                _ = model(x)

            elapsed = []
            for _ in range(REPETITIONS):
                start = time.perf_counter()
                _ = model(x)
                elapsed.append(time.perf_counter() - start)

            median_seconds = float(np.median(elapsed))
            rows.append({
                "batch_size": batch_size,
                "median_batch_latency_ms": median_seconds * 1000,
                "throughput_images_per_second": batch_size / median_seconds,
                "mean_batch_latency_ms": float(np.mean(elapsed)) * 1000,
            })

    with (RESULTS / "throughput_by_batch_size.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure()
    plt.plot([r["batch_size"] for r in rows],
             [r["throughput_images_per_second"] for r in rows], marker="o")
    plt.xlabel("Batch size (images)")
    plt.ylabel("Throughput (images/second)")
    plt.title("Inference throughput vs batch size")
    plt.xticks(BATCH_SIZES)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "throughput_vs_batch_size.png", dpi=160)
    plt.close()

    for row in rows:
        print(f"batch={row['batch_size']:>3}: {row['throughput_images_per_second']:.2f} images/s")
    print("Saved throughput_by_batch_size.csv and throughput_vs_batch_size.png")

if __name__ == "__main__":
    main()
