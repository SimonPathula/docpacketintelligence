from pathlib import Path
import json
import pickle

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

STAGE_02_OUTPUT = PROJECT_ROOT / "stage_02" / "outputs"
INDEX_DIR = PROJECT_ROOT / "stage_03" / "indexes"

MODEL_NAME = "intfloat/multilingual-e5-small"

BATCH_SIZE = 32

CONFIGS = ["long", "short"]


def load_chunks(config):
    path = STAGE_02_OUTPUT / config / "chunks.jsonl"

    chunks = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    return chunks

def tokenize(text):
    return text.lower().split()

def build_bm25(chunks):
    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    return BM25Okapi(corpus)

def build_embeddings(chunks, model):
    texts = [f"passage: {chunk['text']}" for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings.astype("float32")

def save_metadata(chunks, output_dir):
    path = output_dir / "metadata.jsonl"

    with open(path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

def build_index(config, model):
    print(f"\nBuilding index: {config.upper()}")

    chunks = load_chunks(config)

    print(f"Chunks: {len(chunks):,}")

    output_dir = INDEX_DIR / config
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building BM25...")

    bm25 = build_bm25(chunks)

    with open(output_dir / "bm25.pkl", "wb") as file:
        pickle.dump(bm25, file)

    print("Generating embeddings...")

    embeddings = build_embeddings(chunks,model)

    print(f"Embedding shape: {embeddings.shape}")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(index,str(output_dir / "faiss.index"))

    save_metadata(chunks, output_dir)

    print(f"Saved: {output_dir}")
    print(f"Vectors: {index.ntotal:,}")

def main():
    print("=" * 70)
    print("STAGE 3 — BUILD RETRIEVAL INDEXES")
    print("=" * 70)

    device = "cuda"

    print(f"Embedding model: {MODEL_NAME}")
    print(f"Device: {device}")

    model = SentenceTransformer(MODEL_NAME, device=device)

    for config in CONFIGS:
        build_index(
            config,
            model
        )

    print("\nStage 3 indexes built successfully.")


if __name__ == "__main__":
    main()