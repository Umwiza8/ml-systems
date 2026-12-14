# Lab 9: Benchmarking and Acceleration Concepts

## 1. Experimental Setup and Benchmarking Protocol

The experiments evaluated the performance, scalability, computational efficiency, and environmental impact of a Fashion-MNIST convolutional neural network (CNN).

**Hardware and software environment**

- Processor: 12th Gen Intel Core i7-12700H
- CPU configuration: 14 cores, 20 logical processors
- Operating system: Windows 10
- Python: 3.11.8
- PyTorch: 2.14.1+cpu
- NumPy: 1.26.4
- Execution device: CPU

**Benchmarking protocol**

- Workload: Single-sample Fashion-MNIST CNN inference, unless otherwise specified.
- Random seed: 42.
- Warm-up iterations: 10.
- Measurement repetitions: 100.
- Latency measurements: p50, p95, p99, mean, and standard deviation.
- Throughput: Batch sizes of 1, 2, 4, 8, 16, 32, 64, and 128.
- Thread scaling: 1, 2, 4, 8, and 14 threads.
- PyTorch and ONNX Runtime comparison: Five independent rounds, with 10 warm-ups and 100 measurements per runtime in each round.

The benchmark protocol was documented before conducting the measurements.

## 2. Single-Sample Inference Latency

The first experiment measured the time required for the CNN to perform inference on one Fashion-MNIST image.

| Metric | Measured latency |
|---|---:|
| Cold first call | 29.9133 ms |
| p50 | 0.4588 ms |
| p95 | 0.7411 ms |
| p99 | 1.6645 ms |
| Mean | 0.5148 ms |
| Standard deviation | 0.2372 ms |

The first inference took significantly longer than subsequent predictions because of initialization and runtime overhead.

The median latency was 0.4588 ms, indicating that typical inference was fast. The higher p95 and p99 values indicate occasional slower predictions.

## 3. Throughput Versus Batch Size

This experiment investigated how increasing the batch size affected the number of images processed per second.

| Batch size | Throughput (images/second) |
|---:|---:|
| 1 | 2259.63 |
| 2 | 1689.62 |
| 4 | 2632.88 |
| 8 | 3316.68 |
| 16 | 4277.05 |
| 32 | 5219.89 |
| 64 | 5332.89 |
| 128 | 5295.61 |

The highest measured throughput was 5332.89 images per second at batch size 64.

Throughput generally increased as the batch size increased. However, increasing the batch size from 64 to 128 did not improve performance.

This suggests that the system approached a throughput plateau around batch size 64. Larger batches did not provide additional performance benefits for this workload.

## 4. CPU Thread Scaling

The thread-scaling experiment evaluated how the number of CPU threads affected inference latency.

| CPU threads | p50 latency (ms) | Speedup |
|---:|---:|---:|
| 1 | 1.0633 | 1.00x |
| 2 | 0.7761 | 1.37x |
| 4 | 0.3709 | 2.87x |
| 8 | 0.4564 | 2.33x |
| 14 | 0.4381 | 2.43x |

Four threads produced the lowest measured latency of 0.3709 ms and the highest speedup of 2.87x.

The results demonstrate that increasing the number of threads does not always improve performance. Beyond four threads, latency increased rather than decreased.

Possible explanations include thread scheduling overhead, synchronization costs, and the characteristics of the CPU's hybrid architecture.

The results suggest that four threads were the most effective configuration for this particular inference workload.

## 5. Roofline-Style Experiment

The roofline-style experiment examined computational performance using matrix multiplication and memory bandwidth using elementwise addition.

### 5.1 Matrix multiplication

Achieved computational performance was calculated using:

GFLOP/s = (2 x N^3) / execution time

| Matrix size | Achieved performance |
|---:|---:|
| 128 x 128 | 146.143 GFLOP/s |
| 256 x 256 | 302.975 GFLOP/s |
| 512 x 512 | 511.842 GFLOP/s |
| 1024 x 1024 | 411.577 GFLOP/s |
| 2048 x 2048 | 422.757 GFLOP/s |

The highest measured performance was 511.842 GFLOP/s for a 512 x 512 matrix.

Performance increased with matrix size initially, then decreased and stabilized at larger sizes.

Matrix multiplication is generally compute-bound because it performs many arithmetic operations relative to the amount of data transferred.

### 5.2 Elementwise addition

Memory bandwidth was estimated using:

Bandwidth = (3 x 4 x N) / execution time

| Array size | Estimated bandwidth |
|---:|---:|
| 1,000,000 elements | 132.450 GB/s |
| 4,000,000 elements | 76.118 GB/s |
| 16,000,000 elements | 45.270 GB/s |

Elementwise addition has low arithmetic intensity because it performs relatively little computation compared with the amount of data read and written.

Therefore, it is generally memory-bound.

### 5.3 Hardware comparison and interpretation

The processor is an Intel Core i7-12700H. Intel specifies support for up to DDR5-4800 memory and two memory channels. A dual-channel DDR5-4800 configuration has a theoretical interface bandwidth of approximately 76.8 GB/s.

The measured bandwidth of 132.450 GB/s for the smallest array exceeds this DRAM bandwidth estimate. This indicates that cache effects and the effective data traffic must be considered; the result should not be interpreted as sustained DRAM bandwidth.

The larger array measurements are closer to or below the theoretical memory bandwidth estimate.

Intel does not provide a single directly comparable FP32 peak GFLOP/s figure for this hybrid processor on its product specification page. Therefore, the measured matrix multiplication performance is reported without claiming an unsupported theoretical compute peak.

Overall classification:

- Matrix multiplication: Generally compute-bound.
- Elementwise addition: Generally memory-bound.

## 6. Energy Consumption and Carbon Emissions

CodeCarbon was used to estimate the environmental impact of training and inference.

### 6.1 Training

The training experiment consisted of one full epoch over 60,000 Fashion-MNIST images.

| Measurement | Result |
|---|---:|
| Duration | 74.9 seconds |
| Estimated emissions | 0.000661873 kg CO2eq |
| Estimated emissions in grams | 0.662 g CO2eq |

### 6.2 Inference

The inference experiment consisted of 5,000 single-sample inference calls.

| Measurement | Result |
|---|---:|
| Duration | 6.2 seconds |
| Estimated emissions | 0.000062998 kg CO2eq |
| Estimated emissions in grams | 0.063 g CO2eq |

Training produced higher estimated emissions than inference because it involved processing the complete dataset and updating model parameters.

Inference required less time and produced lower estimated emissions.

These values are estimates based on hardware power models and estimated grid carbon intensity. They are not direct measurements of the laptop's electricity consumption.

## 7. PyTorch Versus ONNX Runtime

The final experiment compared the inference performance of the same baseline CNN using PyTorch and ONNX Runtime.

Five independent benchmark rounds were conducted.

| Round | PyTorch p50 (ms) | ONNX Runtime p50 (ms) |
|---:|---:|---:|
| 1 | 0.7677 | 0.4441 |
| 2 | 0.8484 | 0.4535 |
| 3 | 0.8683 | 0.4270 |
| 4 | 0.7800 | 0.4317 |
| 5 | 0.7651 | 0.3924 |

### 7.1 Summary

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean round p50 | 0.8059 ms | 0.4298 ms |
| Standard deviation | 0.0487 ms | 0.0233 ms |

Additional results:

- Absolute latency difference: 0.3761 ms.
- Combined variation: 0.0540 ms.
- Difference exceeds run-to-run variation: Yes.
- Maximum absolute output difference: 0.0000004768.

ONNX Runtime achieved approximately 1.87x the inference speed of PyTorch for this experiment, corresponding to approximately 46.7% lower median latency.

The maximum absolute output difference was very small, indicating close numerical agreement between the two runtimes.

The measured latency difference was substantially larger than the observed run-to-run variation. This provides evidence that ONNX Runtime was faster for the tested model and configuration.

## 8. Overall Discussion

The experiments demonstrated several important aspects of machine-learning system performance.

First, the CNN achieved low single-sample inference latency, with a median of 0.4588 ms. However, cold-start latency was substantially higher, demonstrating the importance of separating initialization overhead from steady-state performance.

Second, throughput improved with batch size until approximately 64 images per batch. Beyond this point, additional batching did not improve performance.

Third, four CPU threads provided the best inference latency. This demonstrates that allocating more CPU threads does not necessarily result in better performance.

Fourth, the roofline-style experiment showed the different characteristics of compute-intensive and memory-intensive workloads. Matrix multiplication achieved its highest measured performance at a matrix size of 512 x 512, while elementwise addition demonstrated sensitivity to data size and memory hierarchy.

Fifth, training had a greater estimated environmental impact than the tested inference workload.

Finally, ONNX Runtime achieved substantially lower inference latency than PyTorch while maintaining very close numerical agreement.

## 9. Limitations

The experiments were conducted on one laptop and one CPU configuration. Results may differ on other hardware.

The measured performance may also be affected by CPU temperature, background applications, power management, memory configuration, and operating-system scheduling.

CodeCarbon provides estimated rather than directly measured energy and emissions values.

The roofline experiment used simplified computational and memory-traffic estimates. Cache behavior means the elementwise bandwidth results cannot all be interpreted as DRAM bandwidth.

The PyTorch and ONNX comparison was performed over five rounds. Although the observed difference exceeded the measured run-to-run variation, additional repetitions would provide stronger statistical evidence.

## 10. Conclusion

This laboratory demonstrated how benchmarking can be used to evaluate the performance and efficiency of machine-learning systems.

The experiments showed that inference latency, throughput, CPU thread allocation, memory behavior, energy consumption, and runtime selection all influence the performance of an AI application.

For the tested Fashion-MNIST CNN, a batch size of 64 provided the highest throughput, four CPU threads provided the lowest measured thread-scaling latency, and ONNX Runtime provided faster inference than PyTorch.

The results emphasize the importance of selecting suitable benchmarking protocols and optimizing machine-learning workloads according to the available hardware.

## 11. Generated Evidence

The following experimental outputs were generated in the `lab09/results/` directory:

- `latency_samples.csv`
- `latency_summary.json`
- `latency_histogram.png`
- `throughput_by_batch_size.csv`
- `throughput_vs_batch_size.png`
- `thread_scaling.csv`
- `thread_scaling_speedup.png`
- `roofline_matmul.csv`
- `roofline_elementwise_add.csv`
- Roofline matrix multiplication plot
- Roofline elementwise addition plot
- `energy_carbon_summary.csv`
- CodeCarbon training tracking CSV
- CodeCarbon inference tracking CSV
- `runtime_comparison_rounds.csv`
- `runtime_comparison_summary.json`

The benchmarking protocol is documented in `lab09/benchmark_protocol.md`.