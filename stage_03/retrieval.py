from pathlib import Path
import json
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-small"


def load_index(config):
    base = Path(__file__).resolve().parent / "indexes" / config

    index = faiss.read_index(str(base / "faiss.index"))

    with open(base / "bm25.pkl", "rb") as file:
        bm25 = pickle.load(file)

    metadata = []

    with open(base / "metadata.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            metadata.append(json.loads(line))

    return index, bm25, metadata


def load_model(device="cuda"):
    return SentenceTransformer(MODEL_NAME, device=device)


def bm25_search(query, bm25, metadata, top_k=20):
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for rank, index in enumerate(indices, 1):
        result = dict(metadata[index])
        result["score"] = float(scores[index])
        result["rank"] = rank
        results.append(result)

    return results


def dense_search(query, model, index, metadata, top_k=20):
    embedding = model.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    scores, indices = index.search(embedding, top_k)

    results = []

    for rank, index_id in enumerate(indices[0], 1):
        if index_id < 0:
            continue

        result = dict(metadata[index_id])
        result["score"] = float(scores[0][rank - 1])
        result["rank"] = rank
        results.append(result)

    return results


def rrf_search(bm25_results, dense_results, top_k=10, rrf_k=60):
    fused = {}

    for result in bm25_results:
        chunk_id = result["chunk_id"]

        if chunk_id not in fused:
            fused[chunk_id] = {
                "result": result,
                "score": 0.0
            }

        fused[chunk_id]["score"] += 1 / (rrf_k + result["rank"])

    for result in dense_results:
        chunk_id = result["chunk_id"]

        if chunk_id not in fused:
            fused[chunk_id] = {
                "result": result,
                "score": 0.0
            }

        fused[chunk_id]["score"] += 1 / (rrf_k + result["rank"])

    ranked = sorted(
        fused.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    results = []

    for rank, item in enumerate(ranked[:top_k], 1):
        result = dict(item["result"])
        result["score"] = item["score"]
        result["rank"] = rank
        results.append(result)

    return results


def hybrid_search(query, model, index, bm25, metadata, top_k=10):
    bm25_results = bm25_search(query, bm25, metadata, 20)

    dense_results = dense_search(query, model, index, metadata, 20)

    return rrf_search(bm25_results, dense_results, top_k)