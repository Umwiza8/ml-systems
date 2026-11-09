
import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import time
import statistics

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lab05.src.autograd_engine import Value

N_SAMPLES = 120
EPOCHS = 10
LEARNING_RATE = 0.1
RUNS = 5

torch.set_num_threads(1)

X, y = make_moons(
    n_samples=N_SAMPLES,
    noise=0.2,
    random_state=42
)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

rng = np.random.default_rng(42)

initial_w1 = rng.normal(0, 0.1, (8, 2))
initial_b1 = np.zeros(8)
initial_w2 = rng.normal(0, 0.1, (1, 8))
initial_b2 = np.zeros(1)

RUN_ORDERS = []

for run in range(RUNS):
    order_rng = np.random.default_rng(100 + run)

    orders = [
        order_rng.permutation(len(X_train))
        for _ in range(EPOCHS)
    ]

    RUN_ORDERS.append(orders)


def sigmoid(value):
    return 1.0 / (1.0 + (-value).exp())


def create_custom_model():
    w1 = [[Value(v) for v in row] for row in initial_w1]
    b1 = [Value(v) for v in initial_b1]

    w2 = [[Value(v) for v in row] for row in initial_w2]
    b2 = [Value(v) for v in initial_b2]

    parameters = (
        [p for row in w1 for p in row]
        + b1
        + [p for row in w2 for p in row]
        + b2
    )

    return w1, b1, w2, b2, parameters


def custom_forward(x, w1, b1, w2, b2):
    hidden = []

    for i in range(8):
        z = sum(
            (w1[i][j] * x[j] for j in range(2)),
            b1[i]
        )
        hidden.append(sigmoid(z))

    output = sum(
        (w2[0][i] * hidden[i] for i in range(8)),
        b2[0]
    )

    return sigmoid(output)


def train_custom(orders):
    w1, b1, w2, b2, parameters = create_custom_model()

    for order in orders:
        for index in order:
            x = X_train[index]
            target = float(y_train[index])

            for parameter in parameters:
                parameter.grad = 0.0

            prediction = custom_forward(x, w1, b1, w2, b2)

            loss = -(
                target * prediction.log()
                + (1 - target) * (1 - prediction).log()
            )

            loss.backward()

            for parameter in parameters:
                parameter.data -= LEARNING_RATE * parameter.grad

    return w1, b1, w2, b2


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


def create_torch_model():
    model = MoonNetwork().double()

    with torch.no_grad():
        model.network[0].weight.copy_(
            torch.tensor(initial_w1, dtype=torch.float64)
        )
        model.network[0].bias.copy_(
            torch.tensor(initial_b1, dtype=torch.float64)
        )
        model.network[2].weight.copy_(
            torch.tensor(initial_w2, dtype=torch.float64)
        )
        model.network[2].bias.copy_(
            torch.tensor(initial_b2, dtype=torch.float64)
        )

    return model


def train_torch(orders):
    model = create_torch_model()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.BCELoss()

    X_tensor = torch.tensor(
        X_train,
        dtype=torch.float64
    )

    y_tensor = torch.tensor(
        y_train.reshape(-1, 1),
        dtype=torch.float64
    )

    for order in orders:
        for index in order:
            optimizer.zero_grad()

            prediction = model(
                X_tensor[index:index + 1]
            )

            loss = criterion(
                prediction,
                y_tensor[index:index + 1]
            )

            loss.backward()
            optimizer.step()

    return model


def custom_accuracy(model):
    w1, b1, w2, b2 = model

    correct = 0

    for x, target in zip(X_test, y_test):
        prediction = custom_forward(x, w1, b1, w2, b2)

        predicted_class = int(prediction.data >= 0.5)

        if predicted_class == target:
            correct += 1

    return correct / len(y_test)


def torch_accuracy(model):
    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float64
    )

    with torch.no_grad():
        predictions = model(X_tensor).numpy().flatten()

    predicted_classes = (
        predictions >= 0.5
    ).astype(int)

    return np.mean(predicted_classes == y_test)


custom_times = []
torch_times = []

custom_accuracies = []
torch_accuracies = []

for run in range(RUNS):
    orders = RUN_ORDERS[run]

    start = time.perf_counter()
    custom_model = train_custom(orders)
    custom_time = time.perf_counter() - start

    start = time.perf_counter()
    torch_model = train_torch(orders)
    torch_time = time.perf_counter() - start

    custom_times.append(custom_time)
    torch_times.append(torch_time)

    custom_accuracies.append(
        custom_accuracy(custom_model)
    )

    torch_accuracies.append(
        torch_accuracy(torch_model)
    )

    print(f"\nRun {run + 1}")
    print(f"Custom engine: {custom_time:.4f} seconds")
    print(f"PyTorch: {torch_time:.4f} seconds")

print("\n========== FINAL RESULTS ==========")

print(
    "Custom engine median:",
    statistics.median(custom_times)
)

print(
    "PyTorch median:",
    statistics.median(torch_times)
)

print(
    "Custom engine accuracy:",
    statistics.median(custom_accuracies)
)

print(
    "PyTorch accuracy:",
    statistics.median(torch_accuracies)
)
