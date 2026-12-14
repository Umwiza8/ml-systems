import time
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
from common import RESULTS, seed_everything, load_model, get_sample, WARMUP, REPETITIONS

def main():
    seed_everything()
    model = load_model()
    x, _ = get_sample()
    max_threads = torch.get_num_threads()
    candidates = [1, 2, 4, 8, max_threads]
    thread_counts = []
    for n in candidates:
        if n <= max_threads and n not in thread_counts:
            thread_counts.append(n)

    rows = []
    for n in thread_counts:
        torch.set_num_threads(n)
        with torch.inference_mode():
            for _ in range(WARMUP):
                _ = model(x)
            elapsed = []
            for _ in range(REPETITIONS):
                start = time.perf_counter()
                _ = model(x)
                elapsed.append((time.perf_counter() - start) * 1000)
        rows.append({"threads": n, "p50_latency_ms": float(np.percentile(elapsed, 50)),
                     "p95_latency_ms": float(np.percentile(elapsed, 95))})

    baseline = rows[0]["p50_latency_ms"]
    for row in rows:
        row["speedup_vs_1_thread"] = baseline / row["p50_latency_ms"]
        row["ideal_linear_speedup"] = row["threads"]
        row["ideal_speedup_gap"] = row["ideal_linear_speedup"] - row["speedup_vs_1_thread"]

    with (RESULTS / "thread_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure()
    plt.plot([r["threads"] for r in rows], [r["speedup_vs_1_thread"] for r in rows], marker="o", label="Measured speedup")
    plt.plot([r["threads"] for r in rows], [r["ideal_linear_speedup"] for r in rows], linestyle="--", marker="x", label="Ideal linear speedup")
    plt.xlabel("CPU threads")
    plt.ylabel("Speedup")
    plt.title("CPU thread scaling")
    plt.xticks([r["threads"] for r in rows])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "thread_scaling_speedup.png", dpi=160)
    plt.close()

    for row in rows:
        print(f"threads={row['threads']}: p50={row['p50_latency_ms']:.4f} ms, speedup={row['speedup_vs_1_thread']:.2f}x")
    best = min(rows, key=lambda r: r["p50_latency_ms"])
    print(f"Lowest measured p50 latency: {best['threads']} thread(s).")
    print("Saved thread_scaling.csv and thread_scaling_speedup.png")

if __name__ == "__main__":
    main()
