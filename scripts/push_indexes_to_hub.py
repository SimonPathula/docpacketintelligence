# ============================================================
# PUSH STAGE 3 RETRIEVAL INDEXES TO HUGGING FACE HUB
#
# Run once (after build_index.py has been run):
#   python scripts/push_indexes_to_hub.py
#
# Prerequisites:
#   huggingface-cli login      (needs HF token with write access)
#   stage_03/indexes/ must contain long/ and short/ subdirs
#
# After running, indexes will be at:
#   https://huggingface.co/datasets/SimonPathula/docpacket-retrieval-indexes
#
# Evaluators/reproducers can skip running build_index.py —
# the pipeline downloads these automatically on first run.
# ============================================================

from pathlib import Path

from huggingface_hub import HfApi, create_repo


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_DIR = PROJECT_ROOT / "stage_03" / "indexes"

REPO_ID = "SimonPathula/docpacket-retrieval-indexes"

REPO_TYPE = "dataset"

PRIVATE = False

COMMIT_MESSAGE = (
    "Upload BM25 + FAISS retrieval indexes "
    "(built from Stage 2 LONG + SHORT corpus)"
)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PUSHING STAGE 3 INDEXES TO HUGGING FACE HUB")
    print("=" * 70)

    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"Index directory not found:\n  {INDEX_DIR}\n"
            "Run stage_03/build_index.py first."
        )

    # Verify expected subdirs exist
    configs = ["long", "short"]
    expected_files = ["faiss.index", "bm25.pkl", "metadata.jsonl"]

    print("\nVerifying index files...")

    total_size = 0.0

    for config in configs:
        config_dir = INDEX_DIR / config

        if not config_dir.exists():
            raise FileNotFoundError(
                f"Missing index directory: {config_dir}\n"
                f"Run build_index.py first."
            )

        for filename in expected_files:
            filepath = config_dir / filename

            if not filepath.exists():
                raise FileNotFoundError(
                    f"Missing index file: {filepath}"
                )

            size_mb = filepath.stat().st_size / (1024 ** 2)
            total_size += size_mb
            print(f"  {config}/{filename:<20} {size_mb:.1f} MB")

    print(f"\nTotal upload size: {total_size:.1f} MB")

    # --------------------------------------------------------
    # Create repo if it doesn't exist
    # --------------------------------------------------------

    api = HfApi()

    print(f"\nCreating/verifying repo: {REPO_ID}")

    create_repo(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        exist_ok=True,
        private=PRIVATE,
    )

    # --------------------------------------------------------
    # Upload index folder
    # --------------------------------------------------------

    print(f"\nUploading indexes to {REPO_ID}...")
    print("(Large files — this may take several minutes)")

    api.upload_folder(
        folder_path=str(INDEX_DIR),
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        commit_message=COMMIT_MESSAGE,
        ignore_patterns=["*.pyc", "__pycache__"],
    )

    print()
    print("=" * 70)
    print("INDEX PUSH COMPLETE")
    print("=" * 70)
    print(
        f"View at: "
        f"https://huggingface.co/datasets/{REPO_ID}"
    )
    print()
    print(
        "The pipeline will now auto-download these indexes\n"
        "when stage_03/indexes/ is absent on a fresh machine."
    )


if __name__ == "__main__":
    main()
