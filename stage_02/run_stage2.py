from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from stage_02.structuring import (
    build_chunks,
    group_pages,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "nutrientdocs/openpss-mirror"
CONFIGS = ["LONG", "SHORT"]
SPLIT = "train"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = (PROJECT_ROOT / "stage_01" / "xlmr_boundary_model")
OUTPUT_DIR = PROJECT_ROOT / "stage_02" / "outputs"
MAX_CHARS = 1800
BATCH_SIZE = 16
MAX_PAGES = None

# Automatically use GPU if available.
DEVICE = ("cuda" if torch.cuda.is_available() else "cpu")

# DATA LOADING
def load_rows(config: str) -> List[Dict[str, Any]]:

    print(f"\nLoading {config}/{SPLIT}...")

    dataset = load_dataset(DATASET, name=config, split=SPLIT)

    if MAX_PAGES is not None:
        dataset = dataset.select(range(min(MAX_PAGES, len(dataset))))

    rows = []
    for row in dataset:
        rows.append(
            {
                "stream_id": row["stream_id"],
                "position": int(row["position"]),
                "text": (row.get("text", row.get("page_text", "")) or ""),
                "label": int(row.get("label", row.get("boundary",0)))
            }
        )
    return rows

# MODEL
def load_boundary_model():

    if not MODEL_DIR.exists():

        raise FileNotFoundError(
            "\nStage 1 model not found:\n"
            f"{MODEL_DIR.resolve()}\n\n"
            "Update MODEL_DIR at the top of "
            "run_stage2.py."
        )

    print("\nLoading Stage 1 XLM-R:")
    print(MODEL_DIR.resolve())
    print(f"Device: {DEVICE}")

    tokenizer = (AutoTokenizer.from_pretrained(MODEL_DIR))

    model = (AutoModelForSequenceClassification.from_pretrained(MODEL_DIR))
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

# BOUNDARY INFERENCE
@torch.inference_mode()
def predict_boundaries(rows: List[Dict[str, Any]], tokenizer, model) -> Tuple[List[int], List[float]]:

    # First page of every stream
    # is always a boundary.
    predictions = [1 for _ in rows]
    probabilities = [1.0 for _ in rows]
    transition_indices = []
    previous_texts = []
    current_texts = []

    # Build page transitions.
    for index in range(1, len(rows)):
        # New stream → first page,
        # therefore no transition example.
        if (rows[index]["stream_id"] != rows[index - 1]["stream_id"]):
            continue

        transition_indices.append(index)
        previous_texts.append(rows[index - 1]["text"])
        current_texts.append(rows[index]["text"])

    total = len(transition_indices)

    print(
        f"Transitions to predict: "
        f"{total:,}"
    )

    # Batched inference.
    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        encoded = tokenizer(previous_texts[start:end],current_texts[start:end],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}
        outputs = model(**encoded)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[:, 1]

        probs = (probs.detach().cpu().tolist())

        for local_index, probability in enumerate(probs):
            row_index = (transition_indices[start + local_index])
            predictions[row_index] = int(probability >= 0.5)
            probabilities[row_index] = float(probability)

        processed = end

        if (start == 0 or processed == total or start % (BATCH_SIZE * 25) == 0):

            print(
                f"  Boundary inference: "
                f"{processed:,}/{total:,}"
            )

    return (predictions, probabilities)

# FILE OUTPUT
def write_json(path: Path, data: Any):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

def write_jsonl(path: Path, rows: List[Dict[str, Any]]):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

# PROCESS ONE CONFIG
def process_config(config: str, tokenizer, model):

    print("\n")
    print("=" * 72)
    print(f"STAGE 2 → {config}/{SPLIT}")
    print("=" * 72)

    rows = load_rows(config)

    print(
        f"Pages loaded: {len(rows):,}"
    )

    if not rows:
        print("No pages found. Skipping.")
        return

    total_start = (time.perf_counter())

    # Stage 1 model
    predictions, probabilities = (predict_boundaries(rows, tokenizer, model))

    boundary_time = (time.perf_counter() - total_start)

    # Stage 2 structure generation
    structure_start = (time.perf_counter())
    documents = group_pages(rows, predictions, probabilities)
    chunks = build_chunks(documents, max_chars=MAX_CHARS)
    structure_time = (time.perf_counter() - structure_start)
    total_time = (time.perf_counter() - total_start)

    # Output paths
    output_dir = (OUTPUT_DIR / config.lower())
    documents_dir = (output_dir / "documents")
    documents_dir.mkdir(parents=True, exist_ok=True)

    # Save documents
    for document in documents:

        document_path = (documents_dir / (document["document_id"] + ".json"))

        write_json(document_path, document)

    # Save chunks
    write_jsonl(output_dir / "chunks.jsonl", chunks)

    # Metrics
    empty_pages = sum(1 for document in documents for page in document["pages"] if not page["text"].strip())

    metrics = {

        "dataset": DATASET,
        "config": config,
        "split": SPLIT,
        "pages_processed": len(rows),
        "documents_generated": len(documents),
        "chunks_generated": len(chunks),
        "average_chunks_per_document": (len(chunks) / len(documents) if documents else 0.0),
        "empty_ocr_pages": (empty_pages),
        "empty_ocr_rate": (empty_pages / len(rows) if rows else 0.0),
        "boundary_inference_time_sec": (boundary_time),
        "structure_generation_time_sec": (structure_time),
        "total_processing_time_sec": (total_time),
        "latency_per_page_ms": (total_time/ len(rows) * 1000 if rows else 0.0)
    }

    write_json(output_dir / "metrics.json", metrics)

    # Print results
    print("\n")
    print(f"RESULTS — {config}")
    print("-" * 72)
    print(f"Pages processed       : {metrics['pages_processed']:,}")
    print(f"Documents generated   : {metrics['documents_generated']:,}")
    print(f"Chunks generated      : {metrics['chunks_generated']:,}")
    print(f"Avg chunks/document   : {metrics['average_chunks_per_document']:.2f}")
    print(f"Empty OCR pages       : {metrics['empty_ocr_pages']:,}")
    print(f"Boundary inference    : {metrics['boundary_inference_time_sec']:.2f}s")
    print(f"Structure generation  : {metrics['structure_generation_time_sec']:.2f}s")
    print(f"Total processing      : {metrics['total_processing_time_sec']:.2f}s")
    print(f"Latency/page          : {metrics['latency_per_page_ms']:.2f}ms")
    print(f"Output                : {output_dir.resolve()}")

def main():

    print("=" * 72)
    print("STAGE 2 — DOCUMENT STRUCTURING")
    print("=" * 72)
    print(f"Dataset       : {DATASET}")
    print("Configurations: LONG + SHORT")
    print(f"Split         : {SPLIT}")
    print(f"Device        : {DEVICE}")
    print(f"Max pages     : {MAX_PAGES}")

    # Load the model only once.
    tokenizer, model = (load_boundary_model())

    # Process BOTH datasets.
    for config in CONFIGS:
        process_config(config, tokenizer, model)

    print("\n")
    print("=" * 72)
    print("STAGE 2 — BOTH CONFIGURATIONS COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()

"""
docpacketintelligence) D:\projects\docpacketintelligence>python -m stage_02.run_stage2
========================================================================
STAGE 2 — DOCUMENT STRUCTURING
========================================================================
Dataset       : nutrientdocs/openpss-mirror
Configurations: LONG + SHORT
Split         : train
Device        : cuda
Max pages     : None

Loading Stage 1 XLM-R:
D:\projects\docpacketintelligence\stage_01\xlmr_boundary_model
Device: cuda
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 201/201 [00:00<00:00, 4568.54it/s]


========================================================================
STAGE 2 → LONG/train
========================================================================

Loading LONG/train...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Pages loaded: 63,815
Transitions to predict: 63,739
  Boundary inference: 16/63,739
  Boundary inference: 416/63,739
  Boundary inference: 816/63,739
  Boundary inference: 1,216/63,739
  Boundary inference: 1,616/63,739
  Boundary inference: 2,016/63,739
  Boundary inference: 2,416/63,739
  Boundary inference: 2,816/63,739
  Boundary inference: 3,216/63,739
  Boundary inference: 3,616/63,739
  Boundary inference: 4,016/63,739
  Boundary inference: 4,416/63,739
  Boundary inference: 4,816/63,739
  Boundary inference: 5,216/63,739
  Boundary inference: 5,616/63,739
  Boundary inference: 6,016/63,739
  Boundary inference: 6,416/63,739
  Boundary inference: 6,816/63,739
  Boundary inference: 7,216/63,739
  Boundary inference: 7,616/63,739
  Boundary inference: 8,016/63,739
  Boundary inference: 8,416/63,739
  Boundary inference: 8,816/63,739
  Boundary inference: 9,216/63,739
  Boundary inference: 9,616/63,739
  Boundary inference: 10,016/63,739
  Boundary inference: 10,416/63,739
  Boundary inference: 10,816/63,739
  Boundary inference: 11,216/63,739
  Boundary inference: 11,616/63,739
  Boundary inference: 12,016/63,739
  Boundary inference: 12,416/63,739
  Boundary inference: 12,816/63,739
  Boundary inference: 13,216/63,739
  Boundary inference: 13,616/63,739
  Boundary inference: 14,016/63,739
  Boundary inference: 14,416/63,739
  Boundary inference: 14,816/63,739
  Boundary inference: 15,216/63,739
  Boundary inference: 15,616/63,739
  Boundary inference: 16,016/63,739
  Boundary inference: 16,416/63,739
  Boundary inference: 16,816/63,739
  Boundary inference: 17,216/63,739
  Boundary inference: 17,616/63,739
  Boundary inference: 18,016/63,739
  Boundary inference: 18,416/63,739
  Boundary inference: 18,816/63,739
  Boundary inference: 19,216/63,739
  Boundary inference: 19,616/63,739
  Boundary inference: 20,016/63,739
  Boundary inference: 20,416/63,739
  Boundary inference: 20,816/63,739
  Boundary inference: 21,216/63,739
  Boundary inference: 21,616/63,739
  Boundary inference: 22,016/63,739
  Boundary inference: 22,416/63,739
  Boundary inference: 22,816/63,739
  Boundary inference: 23,216/63,739
  Boundary inference: 23,616/63,739
  Boundary inference: 24,016/63,739
  Boundary inference: 24,416/63,739
  Boundary inference: 24,816/63,739
  Boundary inference: 25,216/63,739
  Boundary inference: 25,616/63,739
  Boundary inference: 26,016/63,739
  Boundary inference: 26,416/63,739
  Boundary inference: 26,816/63,739
  Boundary inference: 27,216/63,739
  Boundary inference: 27,616/63,739
  Boundary inference: 28,016/63,739
  Boundary inference: 28,416/63,739
  Boundary inference: 28,816/63,739
  Boundary inference: 29,216/63,739
  Boundary inference: 29,616/63,739
  Boundary inference: 30,016/63,739
  Boundary inference: 30,416/63,739
  Boundary inference: 30,816/63,739
  Boundary inference: 31,216/63,739
  Boundary inference: 31,616/63,739
  Boundary inference: 32,016/63,739
  Boundary inference: 32,416/63,739
  Boundary inference: 32,816/63,739
  Boundary inference: 33,216/63,739
  Boundary inference: 33,616/63,739
  Boundary inference: 34,016/63,739
  Boundary inference: 34,416/63,739
  Boundary inference: 34,816/63,739
  Boundary inference: 35,216/63,739
  Boundary inference: 35,616/63,739
  Boundary inference: 36,016/63,739
  Boundary inference: 36,416/63,739
  Boundary inference: 36,816/63,739
  Boundary inference: 37,216/63,739
  Boundary inference: 37,616/63,739
  Boundary inference: 38,016/63,739
  Boundary inference: 38,416/63,739
  Boundary inference: 38,816/63,739
  Boundary inference: 39,216/63,739
  Boundary inference: 39,616/63,739
  Boundary inference: 40,016/63,739
  Boundary inference: 40,416/63,739
  Boundary inference: 40,816/63,739
  Boundary inference: 41,216/63,739
  Boundary inference: 41,616/63,739
  Boundary inference: 42,016/63,739
  Boundary inference: 42,416/63,739
  Boundary inference: 42,816/63,739
  Boundary inference: 43,216/63,739
  Boundary inference: 43,616/63,739
  Boundary inference: 44,016/63,739
  Boundary inference: 44,416/63,739
  Boundary inference: 44,816/63,739
  Boundary inference: 45,216/63,739
  Boundary inference: 45,616/63,739
  Boundary inference: 46,016/63,739
  Boundary inference: 46,416/63,739
  Boundary inference: 46,816/63,739
  Boundary inference: 47,216/63,739
  Boundary inference: 47,616/63,739
  Boundary inference: 48,016/63,739
  Boundary inference: 48,416/63,739
  Boundary inference: 48,816/63,739
  Boundary inference: 49,216/63,739
  Boundary inference: 49,616/63,739
  Boundary inference: 50,016/63,739
  Boundary inference: 50,416/63,739
  Boundary inference: 50,816/63,739
  Boundary inference: 51,216/63,739
  Boundary inference: 51,616/63,739
  Boundary inference: 52,016/63,739
  Boundary inference: 52,416/63,739
  Boundary inference: 52,816/63,739
  Boundary inference: 53,216/63,739
  Boundary inference: 53,616/63,739
  Boundary inference: 54,016/63,739
  Boundary inference: 54,416/63,739
  Boundary inference: 54,816/63,739
  Boundary inference: 55,216/63,739
  Boundary inference: 55,616/63,739
  Boundary inference: 56,016/63,739
  Boundary inference: 56,416/63,739
  Boundary inference: 56,816/63,739
  Boundary inference: 57,216/63,739
  Boundary inference: 57,616/63,739
  Boundary inference: 58,016/63,739
  Boundary inference: 58,416/63,739
  Boundary inference: 58,816/63,739
  Boundary inference: 59,216/63,739
  Boundary inference: 59,616/63,739
  Boundary inference: 60,016/63,739
  Boundary inference: 60,416/63,739
  Boundary inference: 60,816/63,739
  Boundary inference: 61,216/63,739
  Boundary inference: 61,616/63,739
  Boundary inference: 62,016/63,739
  Boundary inference: 62,416/63,739
  Boundary inference: 62,816/63,739
  Boundary inference: 63,216/63,739
  Boundary inference: 63,616/63,739
  Boundary inference: 63,739/63,739


RESULTS — LONG
------------------------------------------------------------------------
Pages processed       : 63,815
Documents generated   : 16,262
Chunks generated      : 107,093
Avg chunks/document   : 6.59
Empty OCR pages       : 12
Boundary inference    : 1424.54s
Structure generation  : 37.30s
Total processing      : 1461.84s
Latency/page          : 22.91ms
Output                : D:\projects\docpacketintelligence\stage_02\outputs\long


========================================================================
STAGE 2 → SHORT/train
========================================================================

Loading SHORT/train...
Pages loaded: 40,715
Transitions to predict: 40,511
  Boundary inference: 16/40,511
  Boundary inference: 416/40,511
  Boundary inference: 816/40,511
  Boundary inference: 1,216/40,511
  Boundary inference: 1,616/40,511
  Boundary inference: 2,016/40,511
  Boundary inference: 2,416/40,511
  Boundary inference: 2,816/40,511
  Boundary inference: 3,216/40,511
  Boundary inference: 3,616/40,511
  Boundary inference: 4,016/40,511
  Boundary inference: 4,416/40,511
  Boundary inference: 4,816/40,511
  Boundary inference: 5,216/40,511
  Boundary inference: 5,616/40,511
  Boundary inference: 6,016/40,511
  Boundary inference: 6,416/40,511
  Boundary inference: 6,816/40,511
  Boundary inference: 7,216/40,511
  Boundary inference: 7,616/40,511
  Boundary inference: 8,016/40,511
  Boundary inference: 8,416/40,511
  Boundary inference: 8,816/40,511
  Boundary inference: 9,216/40,511
  Boundary inference: 9,616/40,511
  Boundary inference: 10,016/40,511
  Boundary inference: 10,416/40,511
  Boundary inference: 10,816/40,511
  Boundary inference: 11,216/40,511
  Boundary inference: 11,616/40,511
  Boundary inference: 12,016/40,511
  Boundary inference: 12,416/40,511
  Boundary inference: 12,816/40,511
  Boundary inference: 13,216/40,511
  Boundary inference: 13,616/40,511
  Boundary inference: 14,016/40,511
  Boundary inference: 14,416/40,511
  Boundary inference: 14,816/40,511
  Boundary inference: 15,216/40,511
  Boundary inference: 15,616/40,511
  Boundary inference: 16,016/40,511
  Boundary inference: 16,416/40,511
  Boundary inference: 16,816/40,511
  Boundary inference: 17,216/40,511
  Boundary inference: 17,616/40,511
  Boundary inference: 18,016/40,511
  Boundary inference: 18,416/40,511
  Boundary inference: 18,816/40,511
  Boundary inference: 19,216/40,511
  Boundary inference: 19,616/40,511
  Boundary inference: 20,016/40,511
  Boundary inference: 20,416/40,511
  Boundary inference: 20,816/40,511
  Boundary inference: 21,216/40,511
  Boundary inference: 21,616/40,511
  Boundary inference: 22,016/40,511
  Boundary inference: 22,416/40,511
  Boundary inference: 22,816/40,511
  Boundary inference: 23,216/40,511
  Boundary inference: 23,616/40,511
  Boundary inference: 24,016/40,511
  Boundary inference: 24,416/40,511
  Boundary inference: 24,816/40,511
  Boundary inference: 25,216/40,511
  Boundary inference: 25,616/40,511
  Boundary inference: 26,016/40,511
  Boundary inference: 26,416/40,511
  Boundary inference: 26,816/40,511
  Boundary inference: 27,216/40,511
  Boundary inference: 27,616/40,511
  Boundary inference: 28,016/40,511
  Boundary inference: 28,416/40,511
  Boundary inference: 28,816/40,511
  Boundary inference: 29,216/40,511
  Boundary inference: 29,616/40,511
  Boundary inference: 30,016/40,511
  Boundary inference: 30,416/40,511
  Boundary inference: 30,816/40,511
  Boundary inference: 31,216/40,511
  Boundary inference: 31,616/40,511
  Boundary inference: 32,016/40,511
  Boundary inference: 32,416/40,511
  Boundary inference: 32,816/40,511
  Boundary inference: 33,216/40,511
  Boundary inference: 33,616/40,511
  Boundary inference: 34,016/40,511
  Boundary inference: 34,416/40,511
  Boundary inference: 34,816/40,511
  Boundary inference: 35,216/40,511
  Boundary inference: 35,616/40,511
  Boundary inference: 36,016/40,511
  Boundary inference: 36,416/40,511
  Boundary inference: 36,816/40,511
  Boundary inference: 37,216/40,511
  Boundary inference: 37,616/40,511
  Boundary inference: 38,016/40,511
  Boundary inference: 38,416/40,511
  Boundary inference: 38,816/40,511
  Boundary inference: 39,216/40,511
  Boundary inference: 39,616/40,511
  Boundary inference: 40,016/40,511
  Boundary inference: 40,416/40,511
  Boundary inference: 40,511/40,511


RESULTS — SHORT
------------------------------------------------------------------------
Pages processed       : 40,715
Documents generated   : 5,631
Chunks generated      : 85,901
Avg chunks/document   : 15.26
Empty OCR pages       : 939
Boundary inference    : 927.97s
Structure generation  : 25.22s
Total processing      : 953.19s
Latency/page          : 23.41ms
Output                : D:\projects\docpacketintelligence\stage_02\outputs\short


========================================================================
STAGE 2 — BOTH CONFIGURATIONS COMPLETE
========================================================================

(docpacketintelligence) D:\projects\docpacketintelligence>
"""