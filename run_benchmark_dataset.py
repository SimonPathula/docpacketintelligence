from datasets import load_dataset
from pipeline import DocumentPacketPipeline

def main():
    print("1. Loading dataset from Hugging Face...")
    # Load the benchmark dataset
    ds = load_dataset("nutrientdocs/doc-split-benchmark", split="test")
    
    # Let's take the first 50 pages from a specific stream as our "packet"
    # (Or you could take the first N rows of the dataset)
    pages = []
    for row in ds:
        pages.append({
            "stream_id": row["stream_id"],
            "position": row["position"],
            "text": row["page_text"] or "" # Ensure it's not None
        })
        if len(pages) >= 50:
            break

    print(f"Loaded {len(pages)} pages.")

    print("\n2. Initializing pipeline in inference mode...")
    # Inference mode triggers Stage 1 (Boundary) -> Stage 2 (Chunking) -> Stage 3 (Temp Index)
    pipeline = DocumentPacketPipeline(mode="inference")

    print("\n3. Processing packet and querying...")
    # Process the 50 pages and query the temporary index
    results = pipeline.process(
        pages=pages,
        query="What is the total amount?", # Change this query to whatever makes sense for the docs
        top_k=3
    )

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    import json
    print(json.dumps(results, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
