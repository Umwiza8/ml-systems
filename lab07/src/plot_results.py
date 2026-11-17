
import csv
import os
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)


def read_csv(filename):
    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "r", newline="") as file:
        return list(csv.DictReader(file))


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def plot_magnitude_pruning():
    data = read_csv("magnitude_pruning_results.csv")

    global_data = [
        row for row in data if row["pruning_type"] == "global"
    ]
    layerwise_data = [
        row for row in data if row["pruning_type"] == "layerwise"
    ]

    global_data.sort(key=lambda x: float(x["actual_sparsity"]))
    layerwise_data.sort(key=lambda x: float(x["actual_sparsity"]))

    global_x = [float(row["actual_sparsity"]) for row in global_data]
    global_y = [float(row["test_accuracy"]) for row in global_data]

    layerwise_x = [float(row["actual_sparsity"]) for row in layerwise_data]
    layerwise_y = [float(row["test_accuracy"]) for row in layerwise_data]

    plt.figure(figsize=(9, 6))

    plt.plot(
        global_x,
        global_y,
        marker="o",
        linewidth=2,
        label="Global pruning"
    )

    plt.plot(
        layerwise_x,
        layerwise_y,
        marker="s",
        linewidth=2,
        label="Layer-wise pruning"
    )

    plt.xlabel("Weight sparsity (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Global vs Layer-wise Magnitude Pruning")
    plt.xticks([0, 25, 50, 75, 90, 95])
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_plot("01_magnitude_pruning_accuracy.png")


def plot_structured_accuracy():
    data = read_csv("structured_pruning_results.csv")
    data.sort(key=lambda x: float(x["filter_removal_percent"]))

    removal = [
        float(row["filter_removal_percent"]) for row in data
    ]
    accuracy = [
        float(row["test_accuracy"]) for row in data
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        removal,
        accuracy,
        marker="o",
        linewidth=2
    )

    plt.axhline(
        91.73,
        linestyle="--",
        label="Original baseline accuracy (91.73%)"
    )

    plt.xlabel("Convolutional filters removed (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Structured Pruning: Filter Removal vs Accuracy")
    plt.xticks([10, 25, 50])
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_plot("02_structured_pruning_accuracy.png")


def plot_structured_compression():
    data = read_csv("structured_pruning_results.csv")
    data.sort(key=lambda x: float(x["filter_removal_percent"]))

    removal = [
        float(row["filter_removal_percent"]) for row in data
    ]
    reduction = [
        float(row["parameter_reduction_percent"]) for row in data
    ]

    plt.figure(figsize=(9, 6))

    plt.plot(
        removal,
        reduction,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Convolutional filters removed (%)")
    plt.ylabel("Parameter count reduction (%)")
    plt.title("Structured Pruning: Model Compression")
    plt.xticks([10, 25, 50])
    plt.grid(True, alpha=0.3)

    save_plot("03_structured_pruning_compression.png")


def plot_storage():
    data = read_csv("storage_latency_results.csv")

    names = [row["model"].replace("_", " ").title() for row in data]
    dense = [float(row["dense_size_mb"]) for row in data]
    sparse = [float(row["sparse_size_mb"]) for row in data]

    positions = list(range(len(names)))
    width = 0.35

    plt.figure(figsize=(9, 6))

    plt.bar(
        [p - width / 2 for p in positions],
        dense,
        width,
        label="Dense checkpoint"
    )

    plt.bar(
        [p + width / 2 for p in positions],
        sparse,
        width,
        label="Sparse encoding"
    )

    plt.xticks(positions, names)
    plt.xlabel("Model")
    plt.ylabel("Storage size (MB)")
    plt.title("Dense vs Sparse Model Storage")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    save_plot("04_dense_vs_sparse_storage.png")


def plot_distillation():
    distillation = read_csv("distillation_results.csv")
    baseline = read_csv("baseline_metrics.csv")[0]

    names = ["Teacher"] + [
        row["model"].replace("student_", "Student ").title()
        for row in distillation
    ]

    accuracies = [float(baseline["test_accuracy"])] + [
        float(row["test_accuracy"]) for row in distillation
    ]

    plt.figure(figsize=(9, 6))

    bars = plt.bar(names, accuracies)

    plt.axhline(
        float(baseline["test_accuracy"]),
        linestyle="--",
        alpha=0.5
    )

    for bar, value in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{value:.2f}%",
            ha="center"
        )

    plt.ylabel("Test accuracy (%)")
    plt.title("Teacher vs Plain Student vs Distilled Student")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.3)

    save_plot("05_knowledge_distillation_accuracy.png")


def main():
    print("GENERATING LAB 7 GRAPHS")
    print("=" * 50)

    plot_magnitude_pruning()
    print("Created: 01_magnitude_pruning_accuracy.png")

    plot_structured_accuracy()
    print("Created: 02_structured_pruning_accuracy.png")

    plot_structured_compression()
    print("Created: 03_structured_pruning_compression.png")

    plot_storage()
    print("Created: 04_dense_vs_sparse_storage.png")

    plot_distillation()
    print("Created: 05_knowledge_distillation_accuracy.png")

    print("\nALL GRAPHS GENERATED SUCCESSFULLY")
    print(f"Output directory: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
