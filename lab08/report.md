# Lab 8 – Model Quantization and Deployment Optimization

## 1. Introduction

The purpose of this laboratory was to explore model compression and optimization techniques used to improve the efficiency of machine learning models during deployment.

The experiments focused on manual quantization, dynamic quantization, static quantization, ONNX model export, and combining different compression techniques.

The experiments used a Convolutional Neural Network (CNN) trained on the FashionMNIST dataset. Model performance was evaluated using accuracy, model size, inference latency, and numerical differences where applicable.

The experiments were performed using PyTorch on a CPU environment with the oneDNN quantization backend.

## 2. Task 1 – Manual Quantization

### Objective

The objective was to implement manual quantization and investigate how reducing numerical precision affects model weights.

### Methodology

The weights of the first convolutional layer of the baseline CNN were selected for quantization. The original weights had 32 output channels.

Three precision levels were tested:

- 8-bit quantization
- 4-bit quantization
- 2-bit quantization

Two quantization approaches were compared:

- **Per-tensor quantization:** One scale factor was used for the entire weight tensor.
- **Per-channel quantization:** Each output channel had its own scale factor.

The quantization error was measured using Mean Squared Error (MSE), Mean Absolute Error (MAE), and maximum absolute error.

### Results

| Bits | Method | MSE | MAE | Maximum Error |
|---|---|---:|---:|---:|
| 8 | Per-tensor | 0.00000101 | 0.000868 | 0.001760 |
| 8 | Per-channel | 0.00000061 | 0.000625 | 0.001665 |
| 4 | Per-tensor | 0.00035876 | 0.016547 | 0.032155 |
| 4 | Per-channel | 0.00018525 | 0.010745 | 0.030343 |
| 2 | Per-tensor | 0.01966888 | 0.127812 | 0.225357 |
| 2 | Per-channel | 0.01044742 | 0.085826 | 0.215339 |

### Discussion

The results show that quantization error increased as the number of bits decreased. This was expected because lower precision provides fewer possible numerical values for representing the original weights.

Per-channel quantization produced lower errors than per-tensor quantization at all three precision levels.

For example, at 4 bits, per-channel quantization reduced MSE from approximately 0.000359 to 0.000185.

The results demonstrate that per-channel quantization can preserve weight information more accurately, particularly when different channels have different numerical ranges.

### Conclusion

Per-channel quantization provided better numerical accuracy than per-tensor quantization in this experiment. However, reducing precision to 2 bits caused a significant increase in quantization error.

## 3. Task 2 – Dynamic Post-Training Quantization

### Objective

The objective was to apply dynamic post-training quantization to the trained CNN and evaluate its effect on model size, accuracy, and inference latency.

### Methodology

The baseline CNN was dynamically quantized using PyTorch with the oneDNN backend.

Dynamic quantization was applied to the Linear layers of the network. The convolutional layers remained in floating-point precision.

The quantized model was evaluated using the FashionMNIST test dataset. Its model size and inference latency were compared with the baseline model.

### Results

| Model | Accuracy | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| Baseline | 91.73% | 4.5536 | 0.6389 |
| Dynamic Quantized | 91.74% | 2.2558 | 0.9737 |

The dynamic quantized model achieved approximately **50.46% model size reduction** while maintaining almost identical accuracy.

However, inference latency increased by approximately 52.40% in this experiment.

### Discussion

Dynamic quantization reduced the model size by converting supported Linear layer weights to lower precision.

Accuracy remained practically unchanged, increasing slightly from 91.73% to 91.74%.

However, the quantized model was slower than the baseline model. This indicates that reducing model size does not necessarily improve inference speed. The additional quantization and dequantization operations can introduce overhead.

Since the convolutional layers remained in floating-point precision, the optimization was limited to the supported Linear layers.

### Conclusion

Dynamic quantization was effective for reducing model storage requirements while preserving accuracy. However, it did not improve inference speed in this CPU experiment.

## 4. Task 3 – Static Post-Training Quantization

### Objective

The objective was to implement static post-training quantization and evaluate its effect on model accuracy, size, and inference latency.

### Methodology

Static quantization was performed using 500 calibration images from the FashionMNIST training dataset.

The calibration dataset was used to estimate activation ranges before quantization.

The model was prepared for quantization using the oneDNN backend. Supported Conv-ReLU and Linear-ReLU operations were fused before conversion.

The resulting quantized model was evaluated against the baseline model.

### Results

| Model | Accuracy | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| Baseline | 91.73% | 4.5535 | 0.7685 |
| Static Quantized | 91.68% | 1.1593 | 5.4407 |

The static quantized model achieved approximately **74.54% model size reduction**.

Accuracy decreased slightly by 0.05 percentage points, from 91.73% to 91.68%.

However, inference latency increased substantially, reaching approximately 7.08 times the baseline latency in this experiment.

### Discussion

Static quantization achieved a greater reduction in model size than dynamic quantization.

The small decrease in accuracy suggests that the calibration process preserved most of the model's predictive performance.

However, the inference latency was significantly higher. This may be influenced by the CPU execution environment, quantized operator implementation, and quantization overhead.

Calibration data is important because it determines the activation ranges used during quantization. If the calibration data does not represent the expected inference data, activation values may be clipped or represented inaccurately.

### Conclusion

Static quantization provided the largest model size reduction among the individual quantization experiments. However, it performed poorly in inference latency on the tested CPU environment.

## 5. Task 4 – ONNX Export and Runtime Verification

### Objective

The objective was to export the trained baseline CNN to ONNX format and verify that the exported model produced outputs consistent with the original PyTorch model.

### Methodology

The baseline CNN was exported using PyTorch's ONNX export functionality.

The exported model was validated using the ONNX checker and executed using ONNX Runtime with the CPUExecutionProvider.

The outputs from PyTorch and ONNX Runtime were compared using maximum and mean absolute differences.

Inference latency was also measured for both implementations.

### Results

| Measurement | Result |
|---|---:|
| PyTorch latency | 0.7759 ms |
| ONNX Runtime latency | 0.6035 ms |
| Maximum output difference | 0.00000128 |
| Mean output difference | 0.00000059 |
| Allowed tolerance | 0.0001 |
| Outputs match | True |

ONNX Runtime was approximately 22.2% faster than PyTorch in this experiment.

### Discussion

The maximum and mean output differences were both significantly below the selected tolerance of 0.0001.

This confirms that the exported ONNX model produced numerically equivalent outputs within the required tolerance.

ONNX Runtime also achieved lower inference latency in the experiment.

The result demonstrates that exporting a model to ONNX can provide an alternative deployment format and potentially improve inference performance, depending on the runtime and hardware environment.

### Conclusion

The ONNX export was successful. The exported model passed validation, produced outputs matching PyTorch within the selected tolerance, and achieved lower measured latency in this experiment.

## 6. Task 5 – Combined Model Compression

### Objective

The objective was to investigate whether combining model compression techniques could provide better results than applying individual techniques.

The experiment compared seven model configurations using accuracy, model size, and inference latency.

### Methodology

The following configurations were evaluated:

1. Baseline model.
2. Structured pruned model.
3. Distilled model.
4. Dynamic quantized model.
5. Static quantized model.
6. Structured pruning combined with dynamic quantization.
7. Knowledge distillation combined with dynamic quantization.

The models were evaluated using the FashionMNIST test dataset.

Model size and inference latency were measured to compare their deployment efficiency.

### Results

| Model | Accuracy | Size (MB) | Latency (ms) |
|---|---:|---:|---:|
| Baseline | 91.73% | 4.5496 | 0.5667 |
| Structured Pruned | 92.09% | 1.9097 | 0.3231 |
| Distilled | 89.34% | 0.3813 | 0.2317 |
| Dynamic Quantized | 91.74% | 2.2525 | 0.9887 |
| Static Quantized | 91.68% | 1.1589 | 4.6851 |
| Pruned + Dynamic Quantized | 92.03% | 0.7610 | 0.5240 |
| Distilled + Dynamic Quantized | 89.34% | 0.1672 | 0.7478 |

### Discussion

The structured pruned model achieved the highest accuracy of 92.09%. It also had lower model size and latency than the baseline model.

The distilled model achieved a significantly smaller size of 0.3813 MB and the lowest latency of 0.2317 ms. However, its accuracy decreased to 89.34%.

The combination of structured pruning and dynamic quantization provided a strong balance between accuracy and model size. It achieved 92.03% accuracy with a model size of 0.7610 MB.

This represented approximately 83.27% model size reduction compared with the baseline.

The distilled and dynamically quantized model achieved the smallest size of all configurations, at 0.1672 MB. However, its accuracy was lower and its latency was higher than that of the distilled model alone.

Static quantization also reduced model size, but it had the highest inference latency among the tested configurations.

The experiments demonstrate that combining compression techniques does not always improve every performance metric. The final choice depends on the requirements of the deployment environment.

### Deployment Recommendation

The structured pruned model is the best overall choice in this experiment because it achieved the highest accuracy, reduced model size, and lower inference latency than the baseline.

For applications where storage is a major limitation, the pruned and dynamically quantized model is a strong alternative.

For environments where the smallest possible model is more important than accuracy, the distilled and dynamically quantized model may be considered.

The final deployment choice should depend on available hardware, memory, latency requirements, and acceptable prediction accuracy.

### Conclusion

Combining compression techniques can improve model efficiency, but the results depend on the combination used.

Structured pruning provided the strongest overall balance, while combining pruning with dynamic quantization achieved a substantial reduction in model size with only a small accuracy decrease.

## 7. Task 6 – Individual Project Milestone

### Objective

The objective was to complete and commit the Lab 4 individual project milestone, including the data pipeline, trained baseline model, and evaluation metrics.

### Project Description

The project used the Adult Census Income dataset to predict whether an individual's income was above $50K.

A Logistic Regression model was implemented as the baseline classifier.

The project included data preparation, preprocessing, feature engineering, model training, and evaluation.

### Data Pipeline

The data pipeline included:

- Data ingestion and validation.
- Data quality and label quality checks.
- Data preprocessing and cleaning.
- Missing-value handling.
- Numerical feature scaling.
- Categorical feature encoding.
- Feature engineering.
- Model training and evaluation.

Two model configurations were compared: one without engineered features and another with engineered features.

The engineered features included:

- `capital_net`: the difference between capital gain and capital loss.
- `hours_per_age`: the relationship between hours worked per week and age.

### Baseline Model Results

The model with engineered features was selected as the final baseline model.

| Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Dataset | Adult Census Income |
| Training samples | 34,163 |
| Testing samples | 14,653 |
| Accuracy | 85.72% |
| F1-score | 66.90% |
| Precision | 75.12% |
| Recall | 60.30% |

The model without engineered features achieved 85.42% accuracy and an F1-score of 66.07%.

The model with engineered features achieved 85.72% accuracy and an F1-score of 66.90%.

This indicates a small improvement after adding the engineered features.

### Saved Project Artifacts

The following files were saved:

- `lab04/src/compare_models.py`
- `lab04/src/custom_transformers.py`
- `lab04/models/baseline_model.joblib`
- `lab04/results/model_comparison.csv`
- `lab04/results/metrics.json`

The trained model was successfully saved and loaded using Joblib.

### Git Version Control

The Lab 4 milestone files were staged and committed separately from the other laboratory work.

Commit message:

`Complete Lab 4 baseline model milestone`

Commit ID:

`d9a3c24`

This completed the individual project milestone and preserved the trained baseline model and its evaluation results in version control.

## 8. Overall Discussion

The experiments demonstrated several approaches for reducing machine learning model size and improving deployment efficiency.

Manual quantization showed that per-channel quantization generally preserved the original weights more accurately than per-tensor quantization.

Dynamic quantization reduced model size while maintaining accuracy, but increased inference latency.

Static quantization achieved a greater reduction in model size but also introduced significant latency overhead in the tested CPU environment.

ONNX export was successful and produced outputs numerically equivalent to the original PyTorch model. ONNX Runtime also achieved lower measured inference latency.

The combined compression experiment demonstrated that structured pruning and dynamic quantization can provide a useful balance between model size, accuracy, and latency.

Overall, the experiments showed that model optimization requires balancing several factors rather than focusing only on model size or accuracy.

## 9. Final Conclusion

This laboratory provided practical experience with model quantization, compression, and deployment optimization.

The experiments demonstrated that different optimization techniques have different effects on model performance.

The structured pruned model achieved the best overall balance in the combined comparison, reaching 92.09% accuracy with a smaller model size and lower latency than the baseline.

The ONNX export also demonstrated the possibility of deploying a trained model through an alternative inference runtime.

One important observation was that smaller models do not always provide faster inference. The hardware environment and runtime implementation have a significant influence on actual performance.

Future improvements could include testing the models on GPU or dedicated edge hardware, experimenting with other quantization configurations, and evaluating inference performance under different deployment conditions.
