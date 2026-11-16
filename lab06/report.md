
## 1. Introduction

The objective of this laboratory was to develop a reproducible machine-learning training pipeline and investigate techniques for improving the performance and efficiency of neural network training.

The experiments focused on training automation, performance profiling, data loading, batch-size selection, optimizer and learning-rate scheduler comparisons, gradient accumulation, and checkpoint recovery.

Fashion-MNIST was selected as the dataset, and a Convolutional Neural Network (CNN) developed in the previous laboratory was used as the baseline model.

The main objectives were:

- Implement a YAML-driven and reproducible training pipeline.
- Track experiments using MLflow.
- Identify performance bottlenecks using PyTorch Profiler.
- Evaluate the influence of DataLoader workers and batch sizes.
- Compare different optimizers and learning-rate schedulers.
- Investigate gradient accumulation.
- Demonstrate checkpoint saving and training recovery.

## 2. Experimental Environment

The experiments were conducted using the following software environment:

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Programming language | Python 3.11.8 |
| Deep learning framework | PyTorch 2.14.1+cpu |
| Hardware acceleration | CPU |
| Dataset | Fashion-MNIST |
| Experiment tracking | MLflow |
| Configuration format | YAML |
| Random seed | 42 |

### 2.1 Dataset

Fashion-MNIST contains 70,000 grayscale images representing ten clothing categories. Each image has a resolution of 28 × 28 pixels.

The dataset was divided into three subsets:

| Dataset subset | Number of images |
|---|---:|
| Training | 55,000 |
| Validation | 5,000 |
| Testing | 10,000 |
| **Total** | **70,000** |

The images were converted into tensors and normalized using a mean of 0.2860 and a standard deviation of 0.3530.

A fixed random seed was used to ensure reproducibility of the dataset split and model initialization.

### 2.2 Baseline CNN Model

The baseline model was a Convolutional Neural Network consisting of two convolutional layers, ReLU activation functions, max-pooling operations, and a fully connected classification layer.

The model contains approximately 20,490 trainable parameters.

The baseline training configuration was:

| Parameter | Value |
|---|---|
| Model | CNN |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Training epochs | 5 |
| Loss function | CrossEntropyLoss |
| Random seed | 42 |
| DataLoader workers | 0 |

The baseline model achieved a test accuracy of **89.50%** and a test loss of 0.2878.

## 3. Reproducible Training Pipeline

### 3.1 YAML-Based Configuration

The training pipeline was reorganized to use a centralized YAML configuration file.

The configuration file stores experiment parameters, dataset settings, model information, training settings, checkpoint configuration, and MLflow tracking settings.

This approach makes it possible to modify experimental parameters without changing the main training implementation.

The configuration is loaded and validated by a dedicated Python module before training begins.

### 3.2 Training Pipeline Implementation

The pipeline was divided into separate modules responsible for:

- Configuration loading and validation.
- Dataset preparation and DataLoader creation.
- CNN model construction.
- Training and evaluation.
- Checkpoint saving.
- Experiment tracking.

This modular organization improves code readability, maintainability, and reproducibility.

### 3.3 MLflow Experiment Tracking

MLflow was integrated to record experiment parameters, training metrics, validation metrics, and generated artifacts.

The following information was logged:

- Model and dataset configuration.
- Random seed and learning rate.
- Batch size and number of epochs.
- Training and validation loss.
- Training and validation accuracy.
- Final test loss and test accuracy.
- Training history and model checkpoint artifacts.

The baseline experiment was completed successfully and its results were stored in the MLflow tracking directory.

### 3.4 Baseline Training Results

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.5346 | 81.18% | 0.3902 | 86.48% |
| 2 | 0.3501 | 87.53% | 0.3359 | 87.86% |
| 3 | 0.3038 | 89.26% | 0.3111 | 89.28% |
| 4 | 0.2802 | 89.94% | 0.3135 | 88.76% |
| 5 | 0.2632 | 90.65% | 0.2780 | 89.86% |

The model demonstrated decreasing training loss and generally improving accuracy throughout training.

The final test accuracy was 89.50%.

## 4. Performance Profiling

### 4.1 Objective

PyTorch Profiler was used to investigate the computational cost of one training epoch and identify the main performance bottleneck.

The following operations were measured:

- Data loading.
- Forward pass.
- Backward pass.
- Optimizer step.

CPU profiling was used because the experimental environment did not have CUDA acceleration available.

### 4.2 Profiling Results

| Operation | Execution time (ms) | Percentage |
|---|---:|---:|
| Data loading | 28,763.72 | 74.95% |
| Forward pass | 4,518.22 | 11.77% |
| Backward pass | 4,264.71 | 11.11% |
| Optimizer step | 831.80 | 2.17% |
| **Total measured time** | **38,378.45** | **100%** |

### 4.3 Analysis

The profiling results indicate that data loading was the largest measured component, accounting for 74.95% of the measured operation time.

The forward and backward passes accounted for 11.77% and 11.11%, respectively. The optimizer step required only 2.17%.

This suggests that the training pipeline spent considerably more time waiting for and preparing batches than performing model computations.

The data-loading scope included waiting for batches and transferring tensors to the device. Therefore, the measured time represents the combined data preparation and transfer overhead rather than isolated disk-reading time.

The results motivated further investigation of DataLoader worker configurations.

## 5. DataLoader Workers Experiment

### 5.1 Objective

The purpose of this experiment was to evaluate how the number of DataLoader workers affects training performance.

Five configurations were tested using:

`num_workers = [0, 1, 2, 4, 8]`

Each configuration was evaluated for one training epoch using the same model and random seed.

### 5.2 Results

| Workers | Epoch time (s) | Throughput (samples/s) |
|---:|---:|---:|
| 0 | 10.797 | 5,094.19 |
| 1 | 13.403 | 4,103.45 |
| 2 | 18.008 | 3,054.21 |
| 4 | 19.990 | 2,751.34 |
| 8 | 29.478 | 1,865.81 |

### 5.3 Analysis

The best performance was achieved with `num_workers=0`, reaching 5,094.19 samples per second.

Increasing the number of workers reduced throughput. The configuration with eight workers was the slowest, requiring 29.478 seconds per epoch.

This behavior indicates that multiprocessing overhead outweighed the benefits of parallel data loading in the tested CPU and Windows environment.

Consequently, `num_workers=0` was selected as the most suitable configuration for the remaining experiments.

## 6. Batch Size Experiment

### 6.1 Objective

This experiment investigated the influence of batch size on training throughput, memory consumption, and model accuracy.

The following batch sizes were evaluated:

`[32, 64, 128, 256, 512]`

Each configuration was trained for five epochs.

### 6.2 Results

| Batch size | Training time (s) | Throughput (samples/s) | Peak memory (MB) | Test accuracy |
|---:|---:|---:|---:|---:|
| 32 | 63.124 | 4,356.53 | 359.16 | 90.61% |
| 64 | 58.815 | 4,675.69 | 364.61 | 89.44% |
| 128 | 55.455 | 4,958.97 | 377.71 | 89.03% |
| 256 | 54.386 | 5,056.41 | 413.96 | 89.01% |
| 512 | 54.015 | 5,091.14 | 460.40 | 87.55% |

### 6.3 Analysis

Increasing the batch size improved training throughput. The highest throughput was achieved with batch size 512, reaching 5,091.14 samples per second.

However, larger batch sizes also increased memory consumption. The measured process memory increased from 359.16 MB with batch size 32 to 460.40 MB with batch size 512.

The highest test accuracy of 90.61% was achieved using batch size 32, while batch size 512 achieved 87.55%.

These results demonstrate a trade-off between computational throughput, memory consumption, and classification accuracy.

Batch size 128 was considered a balanced configuration because it provided relatively high throughput without the higher memory consumption associated with larger batches.

**Measurement limitation:** Memory usage was measured using process RSS sampled at epoch boundaries. Therefore, the reported values represent sampled process memory rather than a continuously measured peak of model-specific memory usage.

## 7. Optimizer and Learning Rate Scheduler Comparison

### 7.1 Objective

This experiment evaluated the impact of different optimizers and learning-rate schedulers on model performance.

Two optimizers were compared:

- Adam.
- SGD with momentum.

Three learning-rate schedulers were evaluated:

- StepLR.
- CosineAnnealingLR.
- ReduceLROnPlateau.

All six combinations were trained for ten epochs using batch size 128.

The initial learning rate was 0.001. SGD used momentum of 0.9.

### 7.2 Results

| Optimizer | Scheduler | Training time (s) | Best validation accuracy | Test accuracy |
|---|---|---:|---:|---:|
| Adam | StepLR | 146.464 | 90.72% | 90.24% |
| Adam | CosineAnnealingLR | 201.261 | 90.68% | 90.26% |
| Adam | ReduceLROnPlateau | 212.983 | 90.90% | 90.56% |
| SGD | StepLR | 239.318 | 86.12% | 86.05% |
| SGD | CosineAnnealingLR | 187.964 | 86.24% | 86.21% |
| SGD | ReduceLROnPlateau | 183.076 | 86.66% | 86.81% |

### 7.3 Analysis

Adam consistently outperformed SGD with momentum across all three scheduler configurations in the tested experiments.

The highest test accuracy of 90.56% was achieved using Adam with ReduceLROnPlateau.

Adam combined with StepLR achieved the shortest training time of 146.464 seconds.

The results indicate that optimizer and learning-rate scheduler selection can significantly affect training performance.

However, both optimizers were evaluated using the same initial learning rate. Further tuning of the SGD learning rate and other hyperparameters could potentially improve its performance.

## 8. Gradient Accumulation Experiment

### 8.1 Objective

Gradient accumulation was investigated to determine whether smaller mini-batches could reproduce the behavior of a larger effective batch size.

Two configurations were compared:

- Normal training with batch size 256.
- Training with batch size 64 and four accumulation steps.

Both configurations were trained for five epochs.

### 8.2 Results

| Metric | Normal batch 256 | Batch 64 with accumulation 4 |
|---|---:|---:|
| Training time (s) | 65.976 | 163.828 |
| Test loss | 0.3171 | 0.3172 |
| Test accuracy | 88.76% | 88.80% |

### 8.3 Analysis

Both configurations achieved almost identical test performance. Normal batch training achieved 88.76% accuracy, while gradient accumulation achieved 88.80%.

However, gradient accumulation required significantly more training time.

This is because the model performed multiple forward and backward passes before updating its weights.

The experiment demonstrates that gradient accumulation can simulate a larger effective batch size using smaller mini-batches. It is particularly useful when hardware memory limitations prevent processing larger batches directly.

In the tested CPU environment, however, the additional computational overhead made normal batch training faster.

## 9. Checkpoint Interruption and Resumption

### 9.1 Objective

The purpose of this experiment was to verify that training could recover from an interruption without restarting from the beginning.

The experiment simulated an interruption after the third training epoch.

The checkpoint stored:

- Model state dictionary.
- Optimizer state dictionary.
- Completed epoch.
- Training history.
- Configuration.
- PyTorch random-number-generator state.

### 9.2 Experimental Procedure

The experiment was performed in four stages:

1. Training was started from scratch and continued through epoch 3.
2. A checkpoint was saved after epoch 3.
3. A new model and optimizer were initialized, and the saved checkpoint was loaded.
4. Training resumed from epoch 4 and continued through epoch 5.

### 9.3 Results

| Epoch | Training loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| 1 | 0.5346 | 0.3902 | 86.48% |
| 2 | 0.3501 | 0.3359 | 87.86% |
| 3 | 0.3038 | 0.3111 | 89.28% |
| 4 | 0.2802 | 0.3135 | 88.76% |
| 5 | 0.2632 | 0.2780 | 89.86% |

The final test loss was 0.2878, and the final test accuracy was 89.50%.

### 9.4 Analysis

The checkpoint was successfully loaded, and the program correctly identified epoch 3 as the last completed epoch.

Training resumed from epoch 4 rather than starting again from epoch 1.

The resumed experiment reproduced the baseline training and evaluation results.

This demonstrates that checkpointing provides a mechanism for recovering training progress after interruptions. It also supports reproducibility and reduces the need to repeat completed training epochs.

The experiment simulated a program restart by reconstructing the model and optimizer within the same script. It verified restoration of the saved PyTorch RNG state, model parameters, optimizer state, and training history.

## 10. Overall Discussion

The experiments provided insight into several important aspects of machine-learning systems.

The profiling experiment identified data loading as the largest measured performance component. The DataLoader experiment showed that using additional workers did not improve performance in the tested environment. Instead, `num_workers=0` achieved the highest throughput.

The batch-size experiment demonstrated that larger batches can improve throughput but may increase memory consumption and reduce test accuracy.

The optimizer and scheduler experiment showed that Adam achieved better classification performance than SGD with momentum under the tested hyperparameter settings. Adam combined with ReduceLROnPlateau achieved the highest test accuracy among the six combinations.

The gradient accumulation experiment demonstrated that smaller mini-batches can achieve similar model performance to a larger batch, although the method required more training time.

Finally, the checkpoint experiment confirmed that training could resume from a saved state without repeating the first three epochs.

Together, these findings demonstrate the importance of considering computational efficiency, memory usage, reproducibility, and model performance when developing machine-learning training systems.

## 11. Conclusion

This laboratory successfully implemented a reproducible machine-learning training pipeline using PyTorch, YAML configuration, and MLflow experiment tracking.

Seven main areas were investigated: reproducible training, performance profiling, DataLoader workers, batch-size selection, optimizer and scheduler comparison, gradient accumulation, and checkpoint recovery.

The experiments showed that performance optimization involves balancing multiple factors rather than maximizing a single metric.

The most important findings were:

- Data loading accounted for 74.95% of the measured profiler operation time.
- `num_workers=0` achieved the highest DataLoader throughput.
- Batch size 512 achieved the highest throughput in the batch-size experiment, while batch size 32 achieved the highest test accuracy.
- Adam with ReduceLROnPlateau achieved the highest test accuracy among the optimizer and scheduler combinations.
- Gradient accumulation achieved nearly identical accuracy to normal batch training but required more time.
- Checkpoint recovery successfully resumed training from epoch 4 and reproduced the baseline results.

Overall, the laboratory demonstrated how reproducible training pipelines, performance profiling, systematic benchmarking, and checkpoint management contribute to more efficient and reliable machine-learning systems.

## 12. Generated Experimental Evidence

The following files were generated during the experiments and are available in the project results directory:

| File | Description |
|---|---|
| `training_history.csv` | Baseline training and validation metrics |
| `profiling_results.csv` | Profiler operation times and percentages |
| `profiling_trace.json` | PyTorch profiler trace |
| `worker_comparison.csv` | DataLoader worker comparison |
| `batch_size_comparison.csv` | Batch-size performance comparison |
| `optimizer_scheduler_comparison.csv` | Optimizer and scheduler comparison |
| `gradient_accumulation_comparison.csv` | Gradient accumulation summary |
| `gradient_accumulation_history.csv` | Gradient accumulation training histories |
| `resume_training_history.csv` | Training history after checkpoint recovery |

The model checkpoints are stored separately in the `lab06/checkpoints/` directory.

MLflow experiment records and artifacts are stored in the configured MLflow tracking directory.
