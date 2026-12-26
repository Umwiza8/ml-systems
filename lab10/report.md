# Lab 10 – Model Deployment and MLOps

## 1. Model Selection and Deployment

The FashionMNIST baseline CNN exported to ONNX in Lab 8 was selected for deployment.

- **Model artifact:** `lab08/checkpoints/baseline_cnn.onnx`
- **Input:** 28 × 28 grayscale image.
- **Input data type:** float32.
- **Input pixel range:** 0–1.
- **Output:** Probabilities for 10 FashionMNIST classes.
- **Inference runtime:** ONNX Runtime with CPU execution provider.

The API receives pixel values in the range [0, 1] and applies the same normalization used during training: mean 0.5 and standard deviation 0.5.

## 2. FastAPI Inference Service

A FastAPI application was implemented in `lab10/app/`.

The service provides:

- `GET /health` – checks whether the API is running.
- `POST /predict` – accepts an image and returns its predicted class, class name, confidence, and class probabilities.
- `GET /monitor/drift` – checks recent input data for potential drift.

The model is loaded once during application startup rather than once per prediction request.

Input validation checks image dimensions, channel count, and pixel values. Invalid requests return HTTP 400 with an error message.

## 3. Testing and Model Accuracy

Automated tests were implemented using pytest.

The test suite covers:
- Input preprocessing and validation.
- API health and prediction endpoints.
- Invalid input handling.
- Model regression accuracy.
- Drift monitoring.
- Retraining policy decisions.

**Test results:**
- Total tests: 20
- Passed: 20
- Failed: 0

The regression test evaluated 1,000 FashionMNIST test images.

- Measured accuracy: **91.90%**
- Minimum required accuracy: **89.73%**
- Result: Passed.

## 4. Load Testing

Locust was used to evaluate API performance at different concurrency levels. Each test ran for 30 seconds.

| Concurrent users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 75 | 0 | 2.57 | 69 | 200 | 220 |
| 10 | 914 | 0 | 31.11 | 5 | 48 | 320 |
| 50 | 4,422 | 0 | 150.60 | 7 | 17 | 41 |
| 100 | 7,976 | 0 | 270.50 | 9 | 34 | 65 |

All four tests completed without failed requests.

The results show that the API handled increasing concurrency and achieved approximately 270.50 requests per second at 100 concurrent users.

The online API latency is higher than offline model inference latency because it also includes HTTP communication, request validation, serialization, and monitoring operations.

Load-testing CSV results are stored in `lab10/results/`.

## 5. Continuous Integration

A GitHub Actions workflow was created at:

`.github/workflows/lab10-tests.yml`

The workflow runs when changes are pushed to or submitted through a pull request targeting the `master` branch.

It checks out the repository, sets up Python 3.11, installs dependencies, and runs the Lab 10 pytest suite.

The workflow is intended to automatically detect test failures before changes are accepted.

## 6. Monitoring and Data Drift

The application records successful prediction requests in:

`lab10/logs/requests.jsonl`

Each log entry contains:
- Timestamp.
- Input image hash.
- Predicted class.
- Prediction confidence.
- Inference latency.

A reference dataset containing pixel values from 100 FashionMNIST training images was created and saved in `lab10/data/reference_pixels.npy`.

The monitoring system uses the two-sample Kolmogorov–Smirnov (KS) test to compare recent input pixel distributions against the reference distribution.

A drift alert is raised when the p-value is below 0.01. At least 20 recent images are required before the drift check is performed.

A simulated drift test using artificial constant-valued images successfully triggered a drift alert.

## 7. Retraining Policy

The retraining policy does not automatically retrain the model. Instead, it identifies when investigation and possible retraining are required.

The policy raises an investigation requirement when:

- Drift persists for at least three consecutive days.
- Model accuracy decreases by more than five percentage points compared with baseline accuracy.

This helps prevent unnecessary retraining based on temporary changes in input data.

## 8. Sources of Hidden Technical Debt

**1. Training-serving preprocessing duplication**

The normalization logic is implemented in the deployment code and must remain consistent with the training pipeline. If training preprocessing changes without updating the serving implementation, training-serving skew may occur and reduce prediction accuracy.

**2. Hardcoded model artifact path**

The application loads the ONNX model from a fixed path inside the Lab 8 directory. This creates a dependency on the repository structure and makes model version management more difficult. A model registry or configurable versioned artifact location would improve maintainability.

## 9. Conclusion

The Lab 10 prototype successfully deploys the FashionMNIST ONNX model through a FastAPI service.

The implementation includes input validation, automated regression and API tests, load testing, request logging, drift detection, a retraining policy, and a GitHub Actions CI workflow.

The regression accuracy requirement was met, all 20 automated tests passed, and the API completed the load tests without failed requests.