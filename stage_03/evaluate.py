from pathlib import Path
import json
import time

from .retrieval import (
    load_index,
    load_model,
    bm25_search,
    dense_search,
    hybrid_search
)


ROOT = Path(__file__).resolve().parent
GROUND_TRUTH = ROOT / "ground_truth_20.json"
OUTPUT_DIR = ROOT / "outputs" / "evaluation"

TOP_K = 10


def load_ground_truth():
    with open(GROUND_TRUTH, "r", encoding="utf-8") as file:
        return json.load(file)["queries"]


def page_overlap(result, item):
    if result["document_id"] != item["document_id"]:
        return False

    result_start = result["page_start"]
    result_end = result["page_end"]

    item_start = item["page_start"]
    item_end = item["page_end"]

    return result_start <= item_end and result_end >= item_start


def is_relevant(result, query):
    for location in query["relevant_locations"]:
        if page_overlap(result, location):
            return True

    return False


def recall_at_k(results, query, k):
    retrieved = results[:k]

    relevant = set()

    for result in retrieved:
        if is_relevant(result, query):
            relevant.add(result["chunk_id"])

    total_relevant = len(query["relevant_locations"])

    if total_relevant == 0:
        return 0.0

    return min(len(relevant) / total_relevant, 1.0)


def reciprocal_rank(results, query):
    for result in results[:TOP_K]:
        if is_relevant(result, query):
            return 1.0 / result["rank"]

    return 0.0


def evaluate_query(query, model, indexes):
    config = query["config"]

    index, bm25, metadata = indexes[config]

    start = time.perf_counter()
    bm25_results = bm25_search(
        query["query"],
        bm25,
        metadata,
        TOP_K
    )
    bm25_time = time.perf_counter() - start

    start = time.perf_counter()
    dense_results = dense_search(
        query["query"],
        model,
        index,
        metadata,
        TOP_K
    )
    dense_time = time.perf_counter() - start

    start = time.perf_counter()
    hybrid_results = hybrid_search(
        query["query"],
        model,
        index,
        bm25,
        metadata,
        TOP_K
    )
    hybrid_time = time.perf_counter() - start

    methods = {
        "bm25": (bm25_results, bm25_time),
        "dense": (dense_results, dense_time),
        "hybrid": (hybrid_results, hybrid_time)
    }

    evaluation = {
        "query_id": query["query_id"],
        "config": config,
        "query": query["query"],
        "methods": {}
    }

    for name, values in methods.items():
        results, latency = values

        evaluation["methods"][name] = {
            "recall@5": recall_at_k(results, query, 5),
            "recall@10": recall_at_k(results, query, 10),
            "mrr@10": reciprocal_rank(results, query),
            "latency_ms": latency * 1000,
            "results": [
                {
                    "rank": result["rank"],
                    "chunk_id": result["chunk_id"],
                    "document_id": result["document_id"],
                    "page_start": result["page_start"],
                    "page_end": result["page_end"],
                    "score": result["score"],
                    "relevant": is_relevant(result, query)
                }
                for result in results
            ]
        }

    return evaluation


def summarize(results):
    summary = {}

    for method in ["bm25", "dense", "hybrid"]:
        rows = [item["methods"][method] for item in results]

        summary[method] = {
            "recall@5": sum(
                row["recall@5"] for row in rows
            ) / len(rows),
            "recall@10": sum(
                row["recall@10"] for row in rows
            ) / len(rows),
            "mrr@10": sum(
                row["mrr@10"] for row in rows
            ) / len(rows),
            "avg_latency_ms": sum(
                row["latency_ms"] for row in rows
            ) / len(rows)
        }

    return summary


def print_summary(summary):
    print("\n")
    print("=" * 75)
    print("STAGE 3 — RETRIEVAL BENCHMARK")
    print("=" * 75)

    print(
        f"{'Method':<12}"
        f"{'Recall@5':>12}"
        f"{'Recall@10':>12}"
        f"{'MRR@10':>12}"
        f"{'Latency ms':>15}"
    )

    print("-" * 75)

    for method, values in summary.items():
        print(
            f"{method:<12}"
            f"{values['recall@5']:>12.4f}"
            f"{values['recall@10']:>12.4f}"
            f"{values['mrr@10']:>12.4f}"
            f"{values['avg_latency_ms']:>15.2f}"
        )

    print("=" * 75)


def save_results(results, summary):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "summary": summary,
        "queries": results
    }

    path = OUTPUT_DIR / "retrieval_benchmark.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2
        )

    return path


def main():
    print("=" * 75)
    print("STAGE 3 — RETRIEVAL EVALUATION")
    print("=" * 75)

    queries = load_ground_truth()

    print(f"Queries: {len(queries)}")

    model = load_model()

    indexes = {}

    for config in ["long", "short"]:
        print(f"Loading {config.upper()} index...")
        indexes[config] = load_index(config)

    results = []

    for i, query in enumerate(queries, 1):
        print(
            f"Evaluating {i}/{len(queries)}: "
            f"{query['query']}"
        )

        results.append(
            evaluate_query(
                query,
                model,
                indexes
            )
        )

    summary = summarize(results)

    print_summary(summary)

    path = save_results(
        results,
        summary
    )

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()