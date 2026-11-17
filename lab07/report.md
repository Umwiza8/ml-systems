# Lab 7: Model Compression and Optimization

## 1. Objective

The aim of this laboratory was to investigate different methods of reducing the size and computational cost of a CNN while maintaining good classification accuracy.

Three techniques were tested: magnitude pruning, structured pruning and knowledge distillation. Storage size and inference latency were also measured.

## 2. Experimental Setup

The experiments used the Fashion-MNIST dataset, containing 70,000 grayscale images divided into 60,000 training images and 10,000 test images.

The models were implemented using Python 3.11 and PyTorch 2.14.1. All experiments were performed on CPU.

The baseline CNN contained 1,191,370 parameters and was trained for five epochs.

| Metric | Result |
|---|---:|
| Test accuracy | 91.73% |
| Model size | 4.55 MB |
| Inference latency | 0.777 ms |
| Training time | 285.89 seconds |

## 3. Magnitude Pruning

Magnitude pruning removes weights with the smallest absolute values. Two methods were tested: global pruning and layer-wise pruning.

The models were tested at sparsity levels between 0% and 95% and fine-tuned for three epochs.

| Sparsity | Global accuracy | Layer-wise accuracy |
|---:|---:|---:|
| 0% | 92.72% | 92.72% |
| 25% | 92.71% | 92.55% |
| 50% | 92.64% | 92.32% |
| 75% | 92.57% | 90.68% |
| 90% | 92.08% | 85.33% |
| 95% | 90.79% | 72.19% |

Global pruning performed better, especially at higher sparsity levels. At 95% sparsity, it maintained 90.79% accuracy, while layer-wise pruning dropped to 72.19%.

The model size remained around 4.55 MB because the zero weights were still stored in dense tensors.

*Figure 1: Global vs Layer-wise Magnitude Pruning.*

## 4. Structured Pruning

Structured pruning removes entire convolutional filters instead of individual weights. The models were tested with 10%, 25% and 50% filter removal.

| Filters removed | Accuracy | Parameters | Size |
|---:|---:|---:|---:|
| 10% | 92.48% | 1,035,905 | 3.96 MB |
| 25% | 92.52% | 821,130 | 3.14 MB |
| 50% | 92.09% | 499,274 | 1.91 MB |

The 50% filter-removal model reduced the parameter count by 58.09% while maintaining 92.09% accuracy. Its measured inference latency was 0.311 ms.

This approach was effective because it reduced the actual dimensions of the network.

*Figures 2 and 3: Structured Pruning Accuracy and Compression.*

## 5. Dense vs Sparse Storage

The storage experiment compared the original dense checkpoints with sparse encodings.

| Model | Dense size | Sparse size |
|---|---:|---:|
| Baseline | 4.55 MB | 9.09 MB |
| Global 90% | 4.55 MB | 0.92 MB |
| Layer-wise 90% | 4.55 MB | 0.92 MB |

Sparse encoding increased the baseline size because most of its weights were nonzero. However, it reduced storage by approximately 79.84% for the 90%-pruned models.

Inference was still performed using dense models. Therefore, sparse storage did not demonstrate a direct inference speed improvement.

*Figure 4: Dense vs Sparse Storage.*

## 6. Knowledge Distillation

Knowledge distillation was tested using the original CNN as the teacher and a smaller CNN as the student.

Two student models were trained: one using normal classification loss and another using both classification loss and teacher predictions.

The distillation settings were temperature 4 and alpha 0.5.

| Metric | Teacher | Plain student | Distilled student |
|---|---:|---:|---:|
| Parameters | 1,191,370 | 98,834 | 98,834 |
| Accuracy | 91.73% | 89.51% | 89.34% |
| Model size | 4.55 MB | 0.381 MB | 0.381 MB |
| Latency | 0.777 ms | 0.218 ms | 0.271 ms |

Both student models were considerably smaller than the teacher. However, the plain student achieved slightly higher accuracy than the distilled student.

Therefore, knowledge distillation did not improve the results under the selected training settings.

*Figure 5: Teacher and Student Model Accuracy.*

## 7. Five Optimization Pillars

| Pillar | Observation |
|---|---|
| Data | Fashion-MNIST was used consistently for training and testing. |
| Model | Global and structured pruning reduced weights or network dimensions. |
| Compute | Structured pruning and the smaller student model showed lower measured inference latency. |
| Energy | Energy consumption was not directly measured. CPU execution was used throughout. |
| Conclusion | Structured pruning provided the clearest practical reduction in model size and latency. |

## 8. Conclusion

The experiments showed that different compression techniques have different advantages.

Global pruning maintained accuracy better at high sparsity levels, while structured pruning reduced the actual model size and parameter count. Knowledge distillation produced a smaller model, but did not improve accuracy compared with training the student normally.

Overall, structured pruning was the most effective approach in terms of practical model compression in these experiments. Further testing would be needed to compare energy consumption and performance on different hardware.