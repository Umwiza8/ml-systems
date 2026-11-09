Lab 5 -- Frameworks and Automatic Differentiation
1. Introduction
The purpose of this lab was to understand automatic differentiation,
implement a small scalar-based reverse-mode autodifferentiation engine,
verify its gradients against established methods, and compare execution
behaviour with PyTorch.

The lab also examined neural-network training performance, computational
graph inspection, and the effect of tensor memory layout on execution
time.
2. Task 1 -- Value Node
A Value class was implemented to represent a scalar value in a
computational graph.

Each node stores:
- data: the scalar numerical value.
- grad: the gradient accumulated during backpropagation.
- _prev: references to the parent nodes.
- _op: the operation that produced the node.
- _backward: a function that propagates the local gradient to its
  parents.
This structure allows each operation to create a new node while
retaining the information needed to calculate derivatives later.
3. Task 2 -- Mathematical Operations
The custom engine implements the following operations:
- Addition
- Multiplication
- Power
- ReLU activation
Additional operations were implemented to support neural-network
training, including subtraction, division, exponential and logarithmic
functions.

Each operation creates an output node and defines a local backward rule
based on the chain rule.

For example, for multiplication (z = a \cdot {=tex}b), the local
derivatives are:
`\frac{\partial z}{\partial b}`{=tex}=a \]

For a power operation (z=a\^n):

\[ `\frac{\partial z}{\partial a}`{=tex}=n a\^{n-1} \]

For ReLU:

\[ `\operatorname{ReLU}`{=tex}(a)=`\max`{=tex}(0,a) \]

Its derivative is 1 when the input is positive and 0 when the input is
non-positive, using the convention implemented in the engine.

## 4. Task 3 -- Backpropagation

The `backward()` method performs reverse-mode automatic differentiation.

It first builds a topological ordering of the computational graph using
depth-first traversal. It then initializes the output gradient to 1 and
visits the nodes in reverse topological order.

Each node's backward function propagates its contribution to its parent
nodes. Gradients are accumulated using addition (`+=`), which is
important when a node contributes to multiple paths in the graph.

The engine was tested with a computational expression and produced:

``` text
Forward result: 49.0
Gradient of a: 42.0
Gradient of b: 28.0
Gradient of c: 14.0
```

## 5. Task 4 -- Gradient Verification

The custom engine was verified using the expression:

\[ f(a,b,c)=`\operatorname{ReLU}`{=tex}((ab+c)\^2) \]

The gradients from the custom engine were compared with PyTorch autograd
and central finite-difference numerical estimates.

The results were:

  -----------------------------------------------------------------------
  Method              Gradient of a      Gradient of b      Gradient of c
  -------------- ------------------ ------------------ ------------------
  Custom engine                42.0               28.0               14.0

  PyTorch                      42.0               28.0               14.0

  Numerical          41.99999999699     28.00000000391     14.00000000373
  estimate                                             
  -----------------------------------------------------------------------

The maximum absolute difference reported by the verification script was:

\[ 3.9137830754 `\times 10`{=tex}\^{-9} \]

The required tolerance was (10\^{-6}). Since the maximum difference was
smaller than this threshold, the verification passed.

## 6. Task 5 -- Neural-Network Training Performance

A small neural network with architecture 2--8--1 was trained on the
`make_moons` binary-classification dataset.

The network used sigmoid activation functions and binary cross-entropy
loss. The custom engine and PyTorch implementation used the same initial
parameters and, for each corresponding run, the same shuffled
training-example order.

Training was repeated five times. The median execution time was used for
comparison.

### Results

  Metric                   Custom engine      PyTorch
  ---------------------- --------------- ------------
  Median training time        0.318440 s   0.163990 s
  Test accuracy                   95.83%       95.83%

PyTorch was approximately 1.94 times faster than the custom engine in
this experiment, while both achieved the same test accuracy.

The custom engine performs scalar calculations using Python objects.
PyTorch uses optimized tensor operations, which helps explain its lower
execution time.

The first PyTorch run took substantially longer than the subsequent
runs, likely because of initialization overhead. Using the median of
five runs reduces the influence of this unusually slow first
measurement.

## 7. Task 6 -- Computational Graph and Execution Performance

### 7.1 Computational graph inspection

The neural network was inspected using PyTorch TorchScript tracing and
freezing. The resulting graph exposed the following operations:

1.  Linear layer from 2 input features to 8 hidden units.
2.  Sigmoid activation.
3.  Linear layer from 8 hidden units to 1 output.
4.  Sigmoid activation.

The graph included the operations `aten::linear` and `aten::sigmoid`,
confirming the structure of the model's forward pass.

The installed PyTorch version displayed deprecation warnings for
`torch.jit.trace` and `torch.jit.freeze`. The experiment nevertheless
completed and produced the graph. These APIs are legacy approaches;
newer PyTorch workflows include `torch.compile` and `torch.export`.

### 7.2 Eager versus traced execution

The model was warmed up before timing. Five measurements were collected,
and the median was used.

  Execution mode     Median time
  ---------------- -------------
  Eager               0.018460 s
  Traced              0.012547 s

Traced execution was approximately 32.0% faster in this particular
experiment.

This result suggests that reusing the traced representation reduced
execution overhead for this small model. The result is specific to the
tested model, hardware and software environment; it should not be
treated as a universal guarantee that tracing is faster.

### 7.3 Tensor properties

The input tensor had the following properties:

  Property     Value
  ------------ -----------------
  Shape        `(64, 2)`
  Data type    `torch.float64`
  Contiguous   `True`

The shape indicates 64 samples, each represented by two features.

### 7.4 Contiguous versus non-contiguous tensors

A contiguous tensor and a non-contiguous view were created with the same
shape and data type. The non-contiguous tensor was produced by selecting
every second column from a larger tensor.

Both tensors had shape `(1024, 1024)` and data type `torch.float64`.

  Tensor layout      Median time
  ---------------- -------------
  Contiguous          0.057248 s
  Non-contiguous      0.092186 s

The contiguous tensor was approximately 37.9% faster for the tested
operation.

A non-contiguous view can have a memory layout in which neighbouring
logical elements are not stored next to one another. This can make
memory access less efficient and can reduce performance. The experiment
demonstrates that tensor layout can affect execution time even when
shape and data type are identical.

## 8. Overall Conclusion

This lab demonstrated how reverse-mode automatic differentiation works
and how gradients can be propagated through a computational graph.

The custom scalar engine successfully implemented mathematical
operations, topological backpropagation and gradient accumulation. Its
results matched PyTorch autograd and numerical gradient estimates within
the required tolerance.

The neural-network experiment showed that the custom engine could train
a small classifier and achieve the same test accuracy as PyTorch,
although PyTorch was faster.

The execution experiments also demonstrated that eager and traced
execution can have different performance, and that non-contiguous memory
layouts can slow down tensor operations.

Overall, the lab provided practical experience with automatic
differentiation, computational graphs, neural-network training, and
performance considerations in machine-learning systems.

## 9. Reproducibility and Environment

The experiments were run in a Python virtual environment on Windows
using CPU-based PyTorch.

Reported package versions:

-   Python: 3.11.8
-   PyTorch: 2.14.1+cpu
-   NumPy: 1.26.4
-   scikit-learn: 1.5.0

The reported timing measurements are environment-dependent and may vary
across machines and repeated executions.