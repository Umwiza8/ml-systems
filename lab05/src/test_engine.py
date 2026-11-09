from lab05.src.autograd_engine import Value

a = Value(2.0)
b = Value(3.0)
c = Value(1.0)

result = ((a * b + c) ** 2).relu().sum()

print("Forward result:", result.data)

result.backward()

print("Gradient of a:", a.grad)
print("Gradient of b:", b.grad)
print("Gradient of c:", c.grad)