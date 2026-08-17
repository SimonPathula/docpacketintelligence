# ============================================================
# PUSH STAGE 1 MODEL TO HUGGING FACE HUB
#
# Run once:
#   python scripts/push_model_to_hub.py
#
# Prerequisites:
#   huggingface-cli login      (needs HF token with write access)
#
# After running, the model will be available at:
#   https://huggingface.co/SimonPathula/docpacket-boundary-classifier
# ============================================================

from pathlib import Path

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "stage_01"
    / "xlmr_boundary_model"
)

REPO_ID = "SimonPathula/docpacket-boundary-classifier"

COMMIT_MESSAGE = "Upload fine-tuned XLM-R boundary classifier (checkpoint-2500, F1=0.8784 LONG)"

PRIVATE = False


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PUSHING STAGE 1 MODEL TO HUGGING FACE HUB")
    print("=" * 70)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found:\n  {MODEL_DIR}\n"
            "Expected: stage_01/xlmr_boundary_model/"
        )

    print(f"\nModel directory : {MODEL_DIR}")
    print(f"Target repo     : {REPO_ID}")
    print(f"Private         : {PRIVATE}")

    # List files being uploaded
    model_files = list(MODEL_DIR.iterdir())
    print(f"\nFiles to upload ({len(model_files)}):")
    for f in sorted(model_files):
        if f.is_file():
            size_mb = f.stat().st_size / (1024 ** 2)
            print(f"  {f.name:<40} {size_mb:.1f} MB")

    print()
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    print("Loading model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR)
    )

    # --------------------------------------------------------
    # Add model card metadata
    # --------------------------------------------------------

    model.config.id2label = {0: "CONTINUATION", 1: "BOUNDARY"}
    model.config.label2id = {"CONTINUATION": 0, "BOUNDARY": 1}

    # --------------------------------------------------------
    # Push tokenizer
    # --------------------------------------------------------

    print(f"\nPushing tokenizer to {REPO_ID}...")

    tokenizer.push_to_hub(
        repo_id=REPO_ID,
        commit_message=COMMIT_MESSAGE,
        private=PRIVATE,
    )

    print("Tokenizer pushed.")

    # --------------------------------------------------------
    # Push model
    # --------------------------------------------------------

    print(f"\nPushing model to {REPO_ID}...")
    print("(This will take a while — model.safetensors is ~1.06 GB)")

    model.push_to_hub(
        repo_id=REPO_ID,
        commit_message=COMMIT_MESSAGE,
        private=PRIVATE,
    )

    print()
    print("=" * 70)
    print("MODEL PUSH COMPLETE")
    print("=" * 70)
    print(f"View at: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
