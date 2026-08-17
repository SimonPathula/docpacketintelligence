import time
import tracemalloc
from collections import Counter

from datasets import load_dataset
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

DATASET_NAME = "nutrientdocs/openpss-mirror"
CONFIG = "LONG"
SPLIT = "test"

# load dataset
def load_test_dataset():
    print("=" * 70)
    print("Loading dataset")
    print("=" * 70)

    print(f"Dataset : {DATASET_NAME}")
    print(f"Config  : {CONFIG}")
    print(f"Split   : {SPLIT}")
    print()

    dataset = load_dataset(DATASET_NAME, CONFIG, split=SPLIT)

    print(dataset)
    print()

    return dataset

# Dataset sanity checks
def inspect_dataset(dataset):
    print("---Dataset information---")

    # Check label distribution
    labels = dataset["label"]
    label_counts = Counter(labels)

    print("Ground-truth label distribution:")
    for label, count in sorted(label_counts.items()):
        percentage = count / len(labels) * 100
        print(
            f"  label={label}: "
            f"{count: } ({percentage:.2f}%)"
        )

    print()

# Naive prediction
def generate_predictions(dataset):
    """
    Naive boundary detector:

        first page of stream -> 1
        every other page     -> 0
    """

    y_true = []
    y_pred = []

    current_stream = None

    start_time = time.perf_counter()

    for row in dataset:

        stream_id = row["stream_id"]
        true_label = int(row["label"])

        # First page of a new stream is always predicted
        # as the beginning of a new document.
        if stream_id != current_stream:
            prediction = 1
            current_stream = stream_id
        else:
            prediction = 0

        y_true.append(true_label)
        y_pred.append(prediction)

    end_time = time.perf_counter()

    inference_time = end_time - start_time

    return y_true, y_pred, inference_time

# Metric calculation
def calculate_metrics(y_true, y_pred, inference_time):

    precision = precision_score(y_true, y_pred, zero_division=0)

    recall = recall_score(y_true, y_pred, zero_division=0)

    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total_pages = len(y_true)

    latency_per_page_ms = (inference_time / total_pages) * 1000

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_pages": total_pages,
        "inference_time": inference_time,
        "latency_per_page_ms": latency_per_page_ms,
    }

# Memory measurement - Used AI for this snippet
def measure_memory(dataset):
    tracemalloc.start()

    start_time = time.perf_counter()

    current_stream = None
    predictions = []

    for row in dataset:

        stream_id = row["stream_id"]

        if stream_id != current_stream:
            prediction = 1
            current_stream = stream_id
        else:
            prediction = 0

        predictions.append(prediction)

    end_time = time.perf_counter()

    current_memory, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    elapsed = end_time - start_time

    return {
        "current_memory_mb": current_memory / (1024 * 1024),
        "peak_memory_mb": peak_memory / (1024 * 1024),
        "elapsed_seconds": elapsed,
    }


# ============================================================
# Final report
# ============================================================

def print_report(metrics, memory_info):
    print("=" * 70)
    print("NAIVE BOUNDARY DETECTION BASELINE")
    print("=" * 70)

    print()
    print("Dataset")
    print("-" * 70)
    print(f"Dataset          : {DATASET_NAME}")
    print(f"Configuration    : {CONFIG}")
    print(f"Split            : {SPLIT}")
    print(f"Pages evaluated  : {metrics['total_pages']:,}")

    print()
    print("Boundary Metrics")
    print("-" * 70)
    print(
        f"Boundary Precision : "
        f"{metrics['precision']:.4f}"
    )
    print(
        f"Boundary Recall    : "
        f"{metrics['recall']:.4f}"
    )
    print(
        f"Boundary F1        : "
        f"{metrics['f1']:.4f}"
    )

    print()
    print("Confusion Matrix")
    print("-" * 70)
    print(f"True Negative  (TN) : {metrics['tn']:,}")
    print(f"False Positive (FP) : {metrics['fp']:,}")
    print(f"False Negative (FN) : {metrics['fn']:,}")
    print(f"True Positive  (TP) : {metrics['tp']:,}")

    print()
    print("Performance")
    print("-" * 70)
    print(
        f"Total inference time : "
        f"{metrics['inference_time']:.6f} seconds"
    )
    print(
        f"Latency per page     : "
        f"{metrics['latency_per_page_ms']:.6f} ms"
    )

    print()
    print("Memory")
    print("-" * 70)
    print(
        f"Peak Python memory   : "
        f"{memory_info['peak_memory_mb']:.4f} MB"
    )

    print()
    print("Model")
    print("-" * 70)
    print("Model size           : 0 MB")
    print("Trainable parameters : 0")

    print()
    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():

    dataset = load_test_dataset()
    inspect_dataset(dataset)

    print("=" * 70)
    print("Running naive baseline")
    print("=" * 70)

    y_true, y_pred, inference_time = generate_predictions(dataset)
    print("Prediction complete.")
    print()

    metrics = calculate_metrics(y_true, y_pred, inference_time)

    print("=" * 70)
    print("Measuring memory")
    print("=" * 70)

    memory_info = measure_memory(dataset)

    print(
        f"Peak Python memory: "
        f"{memory_info['peak_memory_mb']:.4f} MB"
    )
    print()

    print_report(metrics, memory_info)

if __name__ == "__main__":
    main()