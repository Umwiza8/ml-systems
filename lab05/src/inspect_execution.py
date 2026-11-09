
import torch
import torch.nn as nn
import time
import statistics

torch.set_num_threads(1)

class MoonNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 8),
            nn.Sigmoid(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


model = MoonNetwork().double().eval()
example_input = torch.randn(64, 2, dtype=torch.float64)

traced_model = torch.jit.freeze(
    torch.jit.trace(model, example_input)
)

print("========== COMPUTATIONAL GRAPH ==========")
print(traced_model.graph)

print("\n========== TENSOR INFORMATION ==========")
print("Shape:", example_input.shape)
print("Data type:", example_input.dtype)
print("Contiguous:", example_input.is_contiguous())

print("\n========== EAGER VS TRACED EXECUTION ==========")

with torch.no_grad():
    for _ in range(20):
        model(example_input)
        traced_model(example_input)

    eager_times = []
    traced_times = []

    for _ in range(5):
        start = time.perf_counter()
        for _ in range(1000):
            model(example_input)
        eager_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        for _ in range(1000):
            traced_model(example_input)
        traced_times.append(time.perf_counter() - start)

print("Eager median:", statistics.median(eager_times))
print("Traced median:", statistics.median(traced_times))


print("\n========== NON-CONTIGUOUS TENSOR EXPERIMENT ==========")

base = torch.randn(1024, 2048, dtype=torch.float64)

non_contiguous = base[:, ::2]
contiguous = non_contiguous.contiguous()

print("Contiguous tensor:")
print("Shape:", contiguous.shape)
print("Data type:", contiguous.dtype)
print("Contiguous:", contiguous.is_contiguous())

print("\nNon-contiguous tensor:")
print("Shape:", non_contiguous.shape)
print("Data type:", non_contiguous.dtype)
print("Contiguous:", non_contiguous.is_contiguous())

def tensor_operation(x):
    return torch.relu(x * 1.5 + 0.2)

with torch.no_grad():
    for _ in range(10):
        tensor_operation(contiguous)
        tensor_operation(non_contiguous)

    contiguous_times = []
    non_contiguous_times = []

    for _ in range(5):
        start = time.perf_counter()
        for _ in range(50):
            tensor_operation(contiguous)
        contiguous_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        for _ in range(50):
            tensor_operation(non_contiguous)
        non_contiguous_times.append(time.perf_counter() - start)

print("\nContiguous median:",
      statistics.median(contiguous_times))

print("Non-contiguous median:",
      statistics.median(non_contiguous_times))
