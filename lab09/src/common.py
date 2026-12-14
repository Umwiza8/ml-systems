from pathlib import Path
import sys
import random
import platform
import json
import numpy as np
import torch
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
LAB09 = ROOT / "lab09"
RESULTS = LAB09 / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

LAB07_SRC = ROOT / "lab07" / "src"
if str(LAB07_SRC) not in sys.path:
    sys.path.insert(0, str(LAB07_SRC))

from models import OversizedCNN

CHECKPOINT = ROOT / "lab07" / "checkpoints" / "baseline_cnn.pth"
ONNX_MODEL = ROOT / "lab08" / "checkpoints" / "baseline_cnn.onnx"
DATA_ROOT = ROOT / "lab07" / "data"

SEED = 42
WARMUP = 10
REPETITIONS = 100

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_model():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing PyTorch checkpoint: {CHECKPOINT}")
    model = OversizedCNN()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model

def load_test_dataset():
    # Use the already-downloaded Fashion-MNIST test set; do not silently
    # substitute random tensors for the required workload.
    return datasets.FashionMNIST(
        root=str(DATA_ROOT),
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

def get_sample():
    dataset = load_test_dataset()
    image, label = dataset[0]
    return image.unsqueeze(0), int(label)

def get_batch(max_items=128):
    dataset = load_test_dataset()
    images = [dataset[i][0] for i in range(min(max_items, len(dataset)))]
    return torch.stack(images, dim=0)

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def environment_info():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_num_threads_default": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "numpy": np.__version__,
        "seed": SEED,
        "warmup_iterations": WARMUP,
        "measurement_repetitions": REPETITIONS,
    }
