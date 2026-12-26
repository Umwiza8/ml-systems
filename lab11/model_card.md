# Model Card — Fashion-MNIST CNN

## 1. Model Overview

- **Model name:** Fashion-MNIST CNN
- **Architecture:** Convolutional Neural Network (CNN)
- **Framework:** PyTorch
- **Task:** Image classification
- **Output:** 10 clothing categories
- **Input shape:** 1 × 28 × 28 grayscale image
- **Original clean test accuracy:** 89.50%

## 2. Intended Use

The model is designed for educational and experimental image classification tasks using the Fashion-MNIST dataset.

It can be used to:
- Classify grayscale clothing images into predefined categories.
- Demonstrate convolutional neural networks.
- Study model robustness against image corruption and adversarial attacks.

It is not intended for safety-critical applications or real-world decisions about people.

## 3. Training Data

- **Dataset:** Fashion-MNIST
- **Training subset:** 55,000 images
- **Validation subset:** 5,000 images
- **Test dataset:** 10,000 images
- **Image dimensions:** 28 × 28 pixels
- **Number of classes:** 10
- **Preprocessing:** Conversion to tensors and normalization using mean 0.2860 and standard deviation 0.3530.

## 4. Model Performance

### Original model

- Clean test accuracy: 89.50%.

### Robustness evaluation

The model was tested under Gaussian noise, Gaussian blur, brightness changes, and FGSM adversarial attacks.

### Adversarial training

The original model achieved 89.50% clean accuracy. After adversarial training, clean accuracy was 88.86%.

At FGSM epsilon 0.05, accuracy improved from 43.16% to 69.53%.

At epsilon 0.1, accuracy improved from 15.29% to 47.58%.

These results demonstrate improved adversarial robustness with a small reduction in clean accuracy.

## 5. Limitations

- The model was trained on Fashion-MNIST and may not generalize to real-world clothing photographs.
- Performance decreases under strong Gaussian noise and blur.
- The model remains vulnerable to adversarial perturbations.
- The dataset contains small grayscale images and limited visual detail.
- The model has not been evaluated on a broad range of real-world environments.

## 6. Ethical Considerations

- The model should not be used for decisions that affect people's rights, opportunities, or access to services.
- Predictions may be incorrect, so outputs should not be treated as guaranteed results.
- The model's limitations should be communicated clearly.
- Testing should be repeated when the model is adapted to new datasets or applications.

## 7. Responsible Deployment

Before deployment:
- Evaluate performance on representative real-world data.
- Test robustness against expected image distortions.
- Monitor prediction errors and performance degradation.
- Keep a record of model versions and evaluation results.
- Provide human oversight where predictions influence important decisions.

## 8. Conclusion

This model demonstrates the capabilities and limitations of a CNN for Fashion-MNIST classification. Robustness experiments showed that adversarial training can improve resistance to FGSM attacks, although a small clean-accuracy tradeoff remains. The model is suitable for educational experimentation but requires further evaluation before real-world use.