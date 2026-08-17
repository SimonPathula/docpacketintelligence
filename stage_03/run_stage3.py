from stage_03.retrieval import (
    load_index,
    load_model,
    bm25_search,
    dense_search,
    hybrid_search
)

CONFIG = "long"

QUERY = "How should the sample be prepared?"

def print_results(title, results):
    print(f"\n{title}")
    print("-" * 70)

    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Chunk: {result['chunk_id']}")
        print(f"Document: {result['document_id']}")
        print(
            f"Pages: "
            f"{result['page_start']}-"
            f"{result['page_end']}"
        )
        print(f"Text: {result['text'][:500]}")


def main():
    print("=" * 70)
    print("STAGE 3 — RETRIEVAL TEST")
    print("=" * 70)

    print(f"Configuration: {CONFIG}")
    print(f"Query: {QUERY}")

    index, bm25, metadata = load_index(CONFIG)
    model = load_model()

    bm25_results = bm25_search(QUERY, bm25, metadata)

    dense_results = dense_search(QUERY, model, index, metadata)

    hybrid_results = hybrid_search(QUERY, model, index, bm25, metadata)

    print_results("BM25 RESULTS", bm25_results[:5])

    print_results("DENSE RESULTS", dense_results[:5])

    print_results("HYBRID RESULTS", hybrid_results)

if __name__ == "__main__":
    main()