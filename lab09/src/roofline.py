import time
import csv
import platform
import numpy as np
import torch
from common import RESULTS, seed_everything

MATRIX_SIZES = [128, 256, 512, 1024, 2048]
ELEMENT_COUNTS = [1_000_000, 4_000_000, 16_000_000]

def median_operation_time(fn, warmup=2, repetitions=8):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repetitions):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))

def main():
    seed_everything()
    torch.set_num_threads(torch.get_num_threads())
    mat_rows = []
    print("CPU:", platform.processor() or platform.uname().processor)
    print("Logical CPU count:", __import__("os").cpu_count())
    print("PyTorch threads:", torch.get_num_threads())

    for n in MATRIX_SIZES:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        reps = 8 if n <= 512 else (5 if n == 1024 else 3)
        elapsed = median_operation_time(lambda: torch.mm(a, b), warmup=2, repetitions=reps)
        flops = 2.0 * (n ** 3)
        gflops = flops / elapsed / 1e9
        # Approximate FP32 arithmetic intensity for a square GEMM:
        # 2*N^3 operations / (3*N^2*4 bytes).
        intensity = (2.0 * n**3) / (3.0 * n**2 * 4.0)
        mat_rows.append({
            "matrix_size_N": n,
            "median_time_seconds": elapsed,
            "estimated_operations_flops": flops,
            "achieved_gflops": gflops,
            "approx_arithmetic_intensity_flop_per_byte": intensity,
            "repetitions": reps,
        })
        print(f"matmul {n}x{n}: {gflops:.3f} GFLOP/s")

    with (RESULTS / "roofline_matmul.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mat_rows)

    add_rows = []
    for n in ELEMENT_COUNTS:
        a = torch.randn(n, dtype=torch.float32)
        b = torch.randn(n, dtype=torch.float32)
        out = torch.empty_like(a)
        elapsed = median_operation_time(lambda: torch.add(a, b, out=out), warmup=3, repetitions=15)
        bytes_moved = 3 * 4 * n
        bandwidth_gbs = bytes_moved / elapsed / 1e9
        add_rows.append({
            "element_count_N": n,
            "median_time_seconds": elapsed,
            "bytes_moved_estimate": bytes_moved,
            "achieved_bandwidth_GB_per_second": bandwidth_gbs,
            "arithmetic_intensity_flop_per_byte": 1.0 / 12.0,
            "repetitions": 15,
        })
        print(f"elementwise add N={n}: {bandwidth_gbs:.3f} GB/s")

    with (RESULTS / "roofline_elementwise_add.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(add_rows[0].keys()))
        writer.writeheader()
        writer.writerows(add_rows)

    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot([r["matrix_size_N"] for r in mat_rows],
             [r["achieved_gflops"] for r in mat_rows], marker="o")
    plt.xlabel("Matrix dimension N (N x N)")
    plt.ylabel("Achieved performance (GFLOP/s)")
    plt.title("Matrix multiplication performance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "roofline_matmul_gflops.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot([r["element_count_N"] for r in add_rows],
             [r["achieved_bandwidth_GB_per_second"] for r in add_rows], marker="o")
    plt.xlabel("Number of FP32 elements")
    plt.ylabel("Estimated bandwidth (GB/s)")
    plt.title("Element-wise addition memory bandwidth")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "roofline_add_bandwidth.png", dpi=160)
    plt.close()

    print("\nRoofline interpretation guide:")
    print("- Matrix multiplication has high arithmetic intensity and is generally compute-bound.")
    print("- Element-wise addition has about 1/12 FLOP per byte (FP32) and is generally memory-bound.")
    print("- For the report, compare achieved values with published CPU peak compute and memory bandwidth.")
    print("Saved roofline_matmul.csv, roofline_elementwise_add.csv and both roofline plots.")

if __name__ == "__main__":
    main()
