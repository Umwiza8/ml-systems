import time
import csv
import numpy as np
import torch
import onnxruntime as ort
from common import RESULTS, seed_everything, load_model, get_sample, WARMUP, REPETITIONS, ONNX_MODEL

ROUNDS = 5

def measure_torch(model, x):
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        times = []
        for _ in range(REPETITIONS):
            start = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - start) * 1000)
    return times

def measure_onnx(session, input_name, output_name, x_np):
    for _ in range(WARMUP):
        session.run([output_name], {input_name: x_np})
    times = []
    for _ in range(REPETITIONS):
        start = time.perf_counter()
        session.run([output_name], {input_name: x_np})
        times.append((time.perf_counter() - start) * 1000)
    return times

def main():
    seed_everything()
    if not ONNX_MODEL.exists():
        raise FileNotFoundError(f"Missing ONNX model: {ONNX_MODEL}")

    # Fix both runtimes to one CPU thread for a controlled apples-to-apples run.
    torch.set_num_threads(1)
    model = load_model()
    x, _ = get_sample()
    x_np = x.numpy()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(ONNX_MODEL), sess_options=options,
        providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Verify numerical agreement before timing.
    with torch.inference_mode():
        torch_output = model(x).numpy()
    onnx_output = session.run([output_name], {input_name: x_np})[0]
    max_abs_diff = float(np.max(np.abs(torch_output - onnx_output)))

    rows = []
    all_torch = []
    all_onnx = []
    for round_index in range(ROUNDS):
        # Alternate order to reduce systematic order effects.
        if round_index % 2 == 0:
            torch_times = measure_torch(model, x)
            onnx_times = measure_onnx(session, input_name, output_name, x_np)
        else:
            onnx_times = measure_onnx(session, input_name, output_name, x_np)
            torch_times = measure_torch(model, x)

        torch_median = float(np.median(torch_times))
        onnx_median = float(np.median(onnx_times))
        all_torch.append(torch_median)
        all_onnx.append(onnx_median)
        rows.append({
            "round": round_index + 1,
            "pytorch_p50_ms": torch_median,
            "onnx_p50_ms": onnx_median,
            "pytorch_mean_ms": float(np.mean(torch_times)),
            "onnx_mean_ms": float(np.mean(onnx_times)),
        })
        print(f"Round {round_index + 1}: PyTorch p50={torch_median:.4f} ms; ONNX p50={onnx_median:.4f} ms")

    torch_mean = float(np.mean(all_torch))
    onnx_mean = float(np.mean(all_onnx))
    torch_sd = float(np.std(all_torch, ddof=1))
    onnx_sd = float(np.std(all_onnx, ddof=1))
    combined_run_variation = float(np.sqrt(torch_sd**2 + onnx_sd**2))
    difference = abs(torch_mean - onnx_mean)
    summary = {
        "rounds": ROUNDS,
        "warmup_per_round": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "cpu_threads_each_runtime": 1,
        "pytorch_mean_of_round_medians_ms": torch_mean,
        "pytorch_sd_of_round_medians_ms": torch_sd,
        "onnx_mean_of_round_medians_ms": onnx_mean,
        "onnx_sd_of_round_medians_ms": onnx_sd,
        "absolute_difference_ms": difference,
        "combined_run_to_run_variation_ms": combined_run_variation,
        "difference_exceeds_combined_run_variation": difference > combined_run_variation,
        "max_absolute_output_difference": max_abs_diff,
        "interpretation_rule": "Difference exceeds run-to-run variation when absolute difference between runtime mean p50 values is greater than sqrt(sd_pytorch^2 + sd_onnx^2).",
    }

    with (RESULTS / "runtime_comparison_rounds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import json
    with (RESULTS / "runtime_comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nComparison summary")
    print(f"PyTorch mean round p50: {torch_mean:.4f} ms (SD {torch_sd:.4f})")
    print(f"ONNX mean round p50:    {onnx_mean:.4f} ms (SD {onnx_sd:.4f})")
    print(f"Absolute difference:    {difference:.4f} ms")
    print(f"Combined variation:     {combined_run_variation:.4f} ms")
    print("Difference exceeds run-to-run variation:", summary["difference_exceeds_combined_run_variation"])
    print("Maximum absolute output difference:", max_abs_diff)
    print("Saved runtime_comparison_rounds.csv and runtime_comparison_summary.json")

if __name__ == "__main__":
    main()
