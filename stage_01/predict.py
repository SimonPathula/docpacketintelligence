# ============================================================
# STAGE 1 — BOUNDARY CLASSIFIER
#
# Loads the fine-tuned XLM-R boundary classifier from
# Hugging Face Hub (or local cache) and runs inference on
# a sequence of page-transition pairs.
#
# Usage:
#   from stage_01.predict import BoundaryClassifier
#
#   classifier = BoundaryClassifier()
#   predictions, probabilities = classifier.predict(pages)
#
# Input:
#   pages — list of dicts with keys:
#     "stream_id"  : str
#     "position"   : int
#     "text"       : str  (OCR text of the page)
#
# Output:
#   predictions   — list[int], parallel to `pages`
#                   0 = continuation, 1 = boundary
#                   First page of each stream is always 1.
#   probabilities — list[float], boundary probability [0, 1]
# ============================================================

from __future__ import annotations

import gc
import time
from typing import Optional

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULT_MODEL_ID = "SimonPathula/docpacket-boundary-classifier"

MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 4

LOG_EVERY = 2_000


# ============================================================
# BOUNDARY CLASSIFIER
# ============================================================

class BoundaryClassifier:
    """
    XLM-R fine-tuned boundary classifier.

    Downloads from Hugging Face Hub on first use.
    Subsequent runs use the local HF cache.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        self.model_id = model_id
        self.batch_size = batch_size

        if device is None or device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self._tokenizer = None
        self._model = None

    # --------------------------------------------------------
    # Lazy loading
    # --------------------------------------------------------

    def _load(self):
        if self._model is not None:
            return

        print(f"Loading tokenizer from: {self.model_id}")

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id
        )

        print(f"Loading model from: {self.model_id}")

        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.model_id
            )
        )

        self._model.to(self.device)
        self._model.eval()

        print(f"Model loaded on: {self.device}")

    # --------------------------------------------------------
    # Public interface
    # --------------------------------------------------------

    def predict(
        self,
        pages: list[dict],
    ) -> tuple[list[int], list[float]]:
        """
        Run boundary prediction on a list of pages.

        Pages must be sorted by (stream_id, position) order.

        Parameters
        ----------
        pages : list[dict]
            Each dict must have "stream_id", "position", "text".

        Returns
        -------
        predictions : list[int]
            0 = continuation, 1 = boundary (parallel to pages).
        probabilities : list[float]
            Boundary probability in [0, 1] (parallel to pages).
        """
        self._load()

        if not pages:
            return [], []

        # --------------------------------------------------------
        # Build transitions
        # --------------------------------------------------------

        predictions = []
        probabilities = []

        previous_stream = None
        previous_text = None

        transition_indices = []    # indices in `pages` that are transitions
        transition_prev_texts = []
        transition_curr_texts = []

        for index, page in enumerate(pages):

            stream_id = page["stream_id"]
            current_text = page.get("text") or ""
            current_text = str(current_text)

            new_stream = stream_id != previous_stream

            if new_stream:
                # First page of a new stream → always boundary
                predictions.append(1)
                probabilities.append(1.0)
                previous_stream = stream_id
                previous_text = current_text
                continue

            # Interior transition → needs classifier
            transition_indices.append(index)
            transition_prev_texts.append(previous_text)
            transition_curr_texts.append(current_text)

            # Placeholder; filled in after batch inference
            predictions.append(None)
            probabilities.append(None)

            previous_stream = stream_id
            previous_text = current_text

        # --------------------------------------------------------
        # Batch inference on transitions
        # --------------------------------------------------------

        if transition_indices:
            batch_predictions, batch_probabilities = (
                self._run_inference(
                    transition_prev_texts,
                    transition_curr_texts,
                )
            )

            for array_pos, page_index in enumerate(
                transition_indices
            ):
                predictions[page_index] = (
                    batch_predictions[array_pos]
                )
                probabilities[page_index] = (
                    batch_probabilities[array_pos]
                )

        return predictions, probabilities

    # --------------------------------------------------------
    # Batch inference
    # --------------------------------------------------------

    def _run_inference(
        self,
        previous_texts: list[str],
        current_texts: list[str],
    ) -> tuple[list[int], list[float]]:
        """
        Tokenize and run model on a list of (prev, curr) pairs.
        Returns (predictions, boundary_probabilities).
        """
        all_predictions = []
        all_probabilities = []

        total = len(previous_texts)
        processed = 0

        start = time.perf_counter()

        with torch.no_grad():

            for batch_start in range(0, total, self.batch_size):

                batch_prev = previous_texts[
                    batch_start: batch_start + self.batch_size
                ]
                batch_curr = current_texts[
                    batch_start: batch_start + self.batch_size
                ]

                encoded = self._tokenizer(
                    batch_prev,
                    batch_curr,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    padding=True,
                    return_tensors="pt",
                )

                encoded = {
                    key: tensor.to(self.device)
                    for key, tensor in encoded.items()
                }

                logits = self._model(**encoded).logits

                probs = torch.softmax(logits, dim=-1)
                boundary_probs = probs[:, 1].cpu().numpy()
                pred_labels = logits.argmax(dim=-1).cpu().numpy()

                all_predictions.extend(
                    int(p) for p in pred_labels
                )
                all_probabilities.extend(
                    float(p) for p in boundary_probs
                )

                processed += len(batch_prev)

                if processed % LOG_EVERY == 0 or processed == total:
                    elapsed = time.perf_counter() - start
                    print(
                        f"  Processed: "
                        f"{processed:,}/{total:,}"
                        f"  ({elapsed:.1f}s)"
                    )

        return all_predictions, all_probabilities

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    def unload(self):
        """Free GPU memory after inference."""
        self._model = None
        self._tokenizer = None
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
