from pathlib import Path
from common import RESULTS, environment_info, SEED, WARMUP, REPETITIONS, CHECKPOINT, ONNX_MODEL

protocol = f"""# Lab 09 – Benchmark Protocol

## Objective
Measure the performance of the Fashion-MNIST `OversizedCNN` on CPU under
controlled conditions and compare PyTorch with ONNX Runtime.

## Workload and model
- Workload: single-sample inference on a Fashion-MNIST test image.
- Architecture: `OversizedCNN` defined in `lab07/src/models.py`.
- PyTorch checkpoint: `{CHECKPOINT}`
- ONNX model: `{ONNX_MODEL}`
- Input tensor shape: `(1, 1, 28, 28)`, float32.
- Device/provider: CPU / ONNX Runtime CPUExecutionProvider.
- Model is in evaluation mode; gradients are disabled for inference.

## Experimental settings
- Random seed: {SEED}.
- Warm-up: {WARMUP} inference calls before each measured run.
- Repetitions: {REPETITIONS} timed calls per run.
- Latency is measured with `time.perf_counter()` and reported in milliseconds.
- Latency percentiles: p50, p95 and p99.
- Throughput is calculated as `batch_size / elapsed_seconds` (images/second).
- Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128.
- CPU thread counts: 1, 2, 4, 8 and the PyTorch-reported maximum, with duplicates removed.
- Runtime comparison: five independent rounds, each with {WARMUP} warm-ups and
  {REPETITIONS} measured calls per runtime.

## Controlled conditions
1. Close unnecessary applications and browser tabs.
2. Connect the laptop to AC power.
3. Keep the same laptop, CPU, operating system and Python environment.
4. Use the same model weights and identical Fashion-MNIST input for runtime comparisons.
5. Use CPU execution only; do not mix CPU and GPU measurements.
6. Keep the model in evaluation mode and use `torch.inference_mode()`.
7. Set the random seed to {SEED}.
8. Record software versions and CPU details with the results.
9. Avoid running other heavy workloads during measurement.
10. Do not round raw measurements before calculating statistics.

## Measurement procedure
1. Record the software and hardware environment.
2. Load the checkpoint and test input before timing.
3. Measure the first inference separately as a cold/first-call observation.
4. Perform {WARMUP} warm-up calls.
5. Collect {REPETITIONS} individual latency measurements.
6. Calculate p50, p95 and p99 and save all raw samples.
7. Repeat using the required batch sizes and CPU thread counts.
8. Compare PyTorch and ONNX Runtime using the same input, CPU thread setting,
   warm-up count and repetition count.
9. Save CSV files and plots in `lab09/results`.

## Interpretation and limitations
- The first-call latency is reported separately and is not included in steady-state percentiles.
- Percentiles describe the observed run and are not guarantees of future latency.
- Throughput depends on batch size and the chosen measurement method.
- Roofline estimates depend on CPU specifications, memory configuration and workload assumptions.
- CodeCarbon energy and emissions values are estimates, not direct laboratory measurements.
- Conclusions must acknowledge run-to-run variation and system noise.
"""
out = RESULTS.parent / "benchmark_protocol.md"
out.write_text(protocol, encoding="utf-8")
print(f"Protocol written to: {out}")
print("Environment:", environment_info())
