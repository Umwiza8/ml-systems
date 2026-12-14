import csv
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker
from common import RESULTS, DATA_ROOT, seed_everything, load_model, get_sample

BATCH_SIZE = 128
INFERENCE_CALLS = 5000

def tracker_for(name):
    return EmissionsTracker(
        project_name=f"lab09_{name}",
        output_dir=str(RESULTS),
        output_file=f"codecarbon_{name}.csv",
        measure_power_secs=1,
        save_to_file=True,
        log_level="error",
    )

def main():
    seed_everything()
    device = torch.device("cpu")
    train_data = datasets.FashionMNIST(
        root=str(DATA_ROOT), train=True, download=False,
        transform=transforms.ToTensor()
    )
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # Defined training workload: one complete epoch (60,000 training images),
    # starting from fresh model initialization, on CPU.
    model = __import__("models").OversizedCNN().to(device)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    training_tracker = tracker_for("training")
    training_tracker.start()
    start = time.perf_counter()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
    training_seconds = time.perf_counter() - start
    training_emissions = training_tracker.stop()

    # Inference workload: 5,000 single-image forward passes. Report total
    # energy/emissions for the measured session and normalized per inference.
    inference_model = load_model()
    x, _ = get_sample()
    inference_tracker = tracker_for("inference")
    inference_tracker.start()
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(INFERENCE_CALLS):
            _ = inference_model(x)
    inference_seconds = time.perf_counter() - start
    inference_emissions = inference_tracker.stop()

    rows = [
        {"workload": "one_training_epoch_60000_images", "duration_seconds": training_seconds,
         "inference_calls": "", "emissions_kg_co2eq": training_emissions,
         "emissions_per_unit": "one epoch"},
        {"workload": f"{INFERENCE_CALLS}_single_sample_inferences", "duration_seconds": inference_seconds,
         "inference_calls": INFERENCE_CALLS, "emissions_kg_co2eq": inference_emissions,
         "emissions_per_unit": inference_emissions / INFERENCE_CALLS if inference_emissions is not None else ""},
    ]
    with (RESULTS / "energy_carbon_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Training: one full epoch over 60,000 images")
    print(f"Duration: {training_seconds:.1f} seconds; emissions: {training_emissions} kg CO2eq")
    print(f"Inference: {INFERENCE_CALLS} single-sample calls")
    print(f"Duration: {inference_seconds:.1f} seconds; emissions: {inference_emissions} kg CO2eq")
    print("Saved energy_carbon_summary.csv and CodeCarbon tracking CSV files.")
    print("These are estimates based on hardware power models and estimated grid carbon intensity.")

if __name__ == "__main__":
    main()
