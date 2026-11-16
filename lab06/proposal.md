# Individual Project Proposal

**Title:** Optimization and Deployment of a Lightweight CNN for Edge-Based Image Classification

**Student Name:** Umwiza Elizabeth Habimana  
**Student ID:** 70884  
**Dataset:** Fashion-MNIST

### 1. Problem Statement

Deploying machine-learning models on resource-constrained devices requires balancing prediction accuracy, inference speed, and model size. Although convolutional neural networks can achieve good classification performance, their deployment may be limited by hardware resources such as memory and computational capacity.

This project aims to develop and optimize a lightweight Convolutional Neural Network (CNN) for image classification, making it suitable for deployment on resource-constrained computing devices.

### 2. Dataset and Model

The project will use the Fashion-MNIST dataset, which contains 70,000 grayscale images representing ten clothing categories. The dataset consists of 55,000 training images, 5,000 validation images, and 10,000 test images.

The baseline model is a CNN developed using PyTorch. It contains two convolutional layers followed by a fully connected classification layer. The model has approximately 20,490 trainable parameters.

### 3. Success Metrics

The optimized model will be evaluated using:

- Classification accuracy: target of at least 88%.
- Inference latency: no more than 50 milliseconds per image.
- Model size: no more than 5 MB.
- Memory consumption during inference.

The optimized model should maintain reasonable classification accuracy while satisfying the deployment constraints.

### 4. Planned Optimization Techniques

The project will investigate the following optimization methods:

- **Quantization:** Reduce numerical precision, such as converting model weights from FP32 to INT8, to reduce storage and potentially improve inference efficiency.
- **Pruning:** Remove less important model weights or connections to reduce model complexity.
- **Performance evaluation:** Compare the optimized model against the original model in terms of accuracy, latency, and model size.

### 5. Deployment and Evaluation

The model will initially be evaluated in a CPU-based environment. Its performance will be measured before and after optimization. The final results will be compared to determine whether the optimization techniques improve deployment efficiency while maintaining acceptable classification accuracy.

### Expected Outcome

The expected outcome is a compact and efficient CNN that demonstrates the practical application of machine-learning optimization techniques for edge deployment.