
import torch
from lab05.src.autograd_engine import Value

a_val = 2.0
b_val = 3.0
c_val = 1.0

a = Value(a_val)
b = Value(b_val)
c = Value(c_val)

result = ((a * b + c) ** 2).relu().sum()
result.backward()

our_gradients = [a.grad, b.grad, c.grad]

a_t = torch.tensor(a_val, dtype=torch.float64, requires_grad=True)
b_t = torch.tensor(b_val, dtype=torch.float64, requires_grad=True)
c_t = torch.tensor(c_val, dtype=torch.float64, requires_grad=True)

torch_result = ((a_t * b_t + c_t) ** 2).relu().sum()
torch_result.backward()

torch_gradients = [
    a_t.grad.item(),
    b_t.grad.item(),
    c_t.grad.item()
]

def function(a, b, c):
    return max(0.0, (a * b + c) ** 2)

def numerical_gradient(variable, a, b, c, epsilon=1e-6):
    values_plus = [a, b, c]
    values_minus = [a, b, c]

    values_plus[variable] += epsilon
    values_minus[variable] -= epsilon

    result_plus = function(*values_plus)
    result_minus = function(*values_minus)

    return (result_plus - result_minus) / (2 * epsilon)

numerical_gradients = [
    numerical_gradient(0, a_val, b_val, c_val),
    numerical_gradient(1, a_val, b_val, c_val),
    numerical_gradient(2, a_val, b_val, c_val)
]

print("Our engine:", our_gradients)
print("PyTorch:", torch_gradients)
print("Numerical:", numerical_gradients)

differences = []

for i in range(3):
    differences.append(abs(our_gradients[i] - torch_gradients[i]))
    differences.append(abs(our_gradients[i] - numerical_gradients[i]))

max_difference = max(differences)

print("Maximum absolute difference:", max_difference)
print("Verification passed:", max_difference < 1e-6)
