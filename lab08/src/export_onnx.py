
import os
import sys
import json
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort

# Import the Lab 7 model
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

LAB07_SRC = os.path.join(PROJECT_ROOT, "lab07", "src")
sys.path.insert(0, LAB07_SRC)

from models import OversizedCNN

# File paths
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT, "lab07", "checkpoints", "baseline_cnn.pth"
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "lab08", "results")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "lab08", "checkpoints")

ONNX_PATH = os.path.join(
    CHECKPOINT_DIR, "baseline_cnn.onnx"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Load the trained PyTorch model
model = OversizedCNN()

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

# Create a sample input
sample = torch.randn(1, 1, 28, 28)

with torch.inference_mode():
    pytorch_output = model(sample).numpy()

# Export to ONNX
torch.onnx.export(
    model,
    sample,
    ONNX_PATH,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamo=False
)

print("ONNX model exported:", ONNX_PATH)

# Validate ONNX model
onnx_model = onnx.load(ONNX_PATH)
onnx.checker.check_model(onnx_model)

print("ONNX model validation successful.")

# Create ONNX Runtime session
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

session = ort.InferenceSession(
    ONNX_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

# Compare outputs
onnx_output = session.run(
    ["output"],
    {"input": sample.numpy()}
)[0]

difference = np.abs(pytorch_output - onnx_output)

max_difference = float(np.max(difference))
mean_difference = float(np.mean(difference))

print("Maximum output difference:", max_difference)
print("Mean output difference:", mean_difference)

tolerance = 1e-4
outputs_match = max_difference < tolerance

print("Outputs match:", outputs_match)

if not outputs_match:
    raise RuntimeError(
        "ONNX and PyTorch outputs differ beyond the tolerance."
    )

# Measure PyTorch latency
warmup = 50
iterations = 500

with torch.inference_mode():
    for _ in range(warmup):
        model(sample)

    start = time.perf_counter()

    for _ in range(iterations):
        model(sample)

    pytorch_latency = (
        (time.perf_counter() - start) / iterations
    ) * 1000

# Measure ONNX Runtime latency
onnx_input = sample.numpy()

for _ in range(warmup):
    session.run(["output"], {"input": onnx_input})

start = time.perf_counter()

for _ in range(iterations):
    session.run(["output"], {"input": onnx_input})

onnx_latency = (
    (time.perf_counter() - start) / iterations
) * 1000

# Save results
results = {
    "onnx_file": ONNX_PATH,
    "provider": "CPUExecutionProvider",
    "pytorch_latency_ms": pytorch_latency,
    "onnx_latency_ms": onnx_latency,
    "max_output_difference": max_difference,
    "mean_output_difference": mean_difference,
    "tolerance": tolerance,
    "outputs_match": outputs_match
}

results_path = os.path.join(
    OUTPUT_DIR, "onnx_results.json"
)

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

print("\n--- ONNX RESULTS ---")
print(json.dumps(results, indent=4))
print("\nResults saved:", results_path)
