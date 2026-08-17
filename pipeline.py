# ============================================================
# DocPacket Intelligence — Pipeline Orchestrator
#
# Ties Stage 1 (boundary classification), Stage 2 (structuring),
# and Stage 3 (BM25 + E5 + FAISS retrieval) into a single,
# clean interface.
#
# Two modes:
#
#   benchmark — Query against the prebuilt corpus indexes.
#               Used for the 100-query evaluation.
#               Downloads indexes from HF Hub if not present.
#
#   inference — Build a fresh index from a new set of pages.
#               Used when you supply a new document packet.
#               Stage 1 classifies page boundaries on-the-fly.
#
# Quick start (benchmark mode):
#
#   from pipeline import DocumentPacketPipeline
#
#   pipeline = DocumentPacketPipeline()
#   results = pipeline.query(
#       query="Welke informatieplicht geldt er voor MoU's?",
#       config="long",
#   )
#   print(results)
#
# Quick start (inference mode — supply pre-extracted page rows):
#
#   pipeline = DocumentPacketPipeline(mode="inference")
#   results = pipeline.process(
#       pages=pages,            # list of {"stream_id", "position", "text"}
#       query="...",
#   )
# ============================================================

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

import faiss
import numpy as np
import torch
import yaml
from rank_bm25 import BM25Okapi

from stage_01.predict import BoundaryClassifier
from stage_02.structuring import build_chunks, group_pages
from stage_03.retrieval import (
    hybrid_search,
    load_index,
    load_model,
    load_reranker,
)
from stage_03.text_utils import (
    chunk_dense_text,
    chunk_index_text,
    text_fingerprint,
    tokenize,
)


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# ============================================================
# RESULT SCHEMA
# ============================================================

def _format_result(result: dict) -> dict:
    """
    Normalise a raw retrieval result to the canonical output schema:
      document_id, page_start, page_end, score, evidence
    """
    return {
        "document_id": result.get("document_id", ""),
        "page_start": result.get("page_start"),
        "page_end": result.get("page_end"),
        "score": round(float(result.get("score", 0.0)), 4),
        "evidence": (
            result.get("text", "")[:500]  # truncate long passages
        ),
    }


# ============================================================
# PIPELINE
# ============================================================

class DocumentPacketPipeline:
    """
    End-to-end DocPacket Intelligence pipeline.

    Parameters
    ----------
    mode : "benchmark" | "inference"
        See module docstring.
    config_path : Path, optional
        Override default configs/config.yaml.
    device : str, optional
        "cuda", "cpu", or "auto" (default).
    enable_reranker : bool
        Enable cross-encoder reranking (slower, higher quality).
    """

    def __init__(
        self,
        mode: Literal["benchmark", "inference"] = "benchmark",
        config_path: Optional[Path] = None,
        device: Optional[str] = None,
        enable_reranker: bool = True,
    ):
        cfg = _load_config()

        self.mode = mode
        self.cfg = cfg

        # Resolve device
        if device is None or device == "auto":
            self.device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device

        self.enable_reranker = enable_reranker

        # Stage 1 config
        s1 = cfg.get("stage1", {})
        self._model_id = s1.get(
            "model_id",
            "SimonPathula/docpacket-boundary-classifier",
        )
        self._s1_batch_size = int(s1.get("batch_size", 4))

        # Stage 2 config
        s2 = cfg.get("stage2", {})
        self._max_chars = int(s2.get("max_chars", 800))
        self._overlap_chars = int(s2.get("overlap_chars", 150))

        # Stage 3 config
        s3 = cfg.get("stage3", {})
        self._top_k = int(s3.get("top_k", 10))
        self._candidate_k = int(s3.get("candidate_k", 200))
        self._reranker_model = s3.get(
            "reranker_model",
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        )

        # Lazy-loaded components
        self._classifier: Optional[BoundaryClassifier] = None
        self._embed_model = None
        self._reranker = None

        # Preloaded corpus indexes (benchmark mode)
        self._corpus_indexes: Dict[str, tuple] = {}

        print(
            f"DocumentPacketPipeline initialised "
            f"[mode={mode}, device={self.device}]"
        )

    # --------------------------------------------------------
    # Lazy loaders
    # --------------------------------------------------------

    def _get_classifier(self) -> BoundaryClassifier:
        if self._classifier is None:
            self._classifier = BoundaryClassifier(
                model_id=self._model_id,
                device=self.device,
                batch_size=self._s1_batch_size,
            )
        return self._classifier

    def _get_embed_model(self):
        if self._embed_model is None:
            self._embed_model = load_model(device=self.device)
        return self._embed_model

    def _get_reranker(self):
        if self._reranker is None and self.enable_reranker:
            self._reranker = load_reranker(
                device=self.device,
                model_name=self._reranker_model,
            )
        return self._reranker

    def _get_corpus_index(self, config: str):
        """Load (and cache) the prebuilt corpus index for `config`."""
        if config not in self._corpus_indexes:
            print(f"Loading corpus index: {config}...")
            self._corpus_indexes[config] = load_index(config)
        return self._corpus_indexes[config]

    # --------------------------------------------------------
    # BENCHMARK MODE
    # --------------------------------------------------------

    def query(
        self,
        query: str,
        config: str = "long",
        top_k: Optional[int] = None,
    ) -> dict:
        """
        Query the prebuilt corpus index (benchmark mode).

        Parameters
        ----------
        query : str
            Natural language question.
        config : "long" | "short"
            Which corpus index to search.
        top_k : int, optional
            Number of results (defaults to config value).

        Returns
        -------
        dict with keys:
          query, config, results (list of evidence dicts)
        """
        if self.mode != "benchmark":
            raise RuntimeError(
                "query() is only available in benchmark mode. "
                "Use process() for inference mode."
            )

        top_k = top_k or self._top_k

        index, bm25, metadata = self._get_corpus_index(config)
        model = self._get_embed_model()
        reranker = self._get_reranker() if self.enable_reranker else None

        start = time.perf_counter()

        raw_results = hybrid_search(
            query=query,
            model=model,
            index=index,
            bm25=bm25,
            metadata=metadata,
            top_k=top_k,
            candidate_k=self._candidate_k,
            reranker=reranker,
        )

        elapsed = time.perf_counter() - start

        return {
            "query": query,
            "config": config,
            "latency_ms": round(elapsed * 1000, 1),
            "results": [_format_result(r) for r in raw_results],
        }

    # --------------------------------------------------------
    # INFERENCE MODE
    # --------------------------------------------------------

    def process(
        self,
        pages: list[dict],
        query: str,
        top_k: Optional[int] = None,
    ) -> dict:
        """
        Run the full pipeline on a new set of pages (inference mode).

        Stages:
          1. Boundary classification (XLM-R from HF Hub)
          2. Document structuring + chunking (800/150 chars)
          3. Build temporary FAISS + BM25 index
          4. Hybrid retrieval + reranking

        Parameters
        ----------
        pages : list[dict]
            Each dict must have "stream_id", "position", "text".
            Pages must be sorted in reading order.
        query : str
            Natural language question to answer.
        top_k : int, optional
            Number of results.

        Returns
        -------
        dict with keys:
          query, results (list of evidence dicts),
          stage1_boundaries, stage2_documents, stage2_chunks
        """
        if self.mode != "inference":
            raise RuntimeError(
                "process() is only available in inference mode. "
                "Use query() for benchmark mode."
            )

        top_k = top_k or self._top_k

        # --------------------------------------------------------
        # Stage 1 — Boundary classification
        # --------------------------------------------------------

        print("\n" + "=" * 60)
        print("STAGE 1 — BOUNDARY CLASSIFICATION")
        print("=" * 60)

        s1_start = time.perf_counter()

        classifier = self._get_classifier()
        predictions, probabilities = classifier.predict(pages)

        s1_elapsed = time.perf_counter() - s1_start

        boundary_count = sum(1 for p in predictions if p == 1)

        print(
            f"Pages:      {len(pages):,}\n"
            f"Boundaries: {boundary_count:,}\n"
            f"Time:       {s1_elapsed:.2f}s"
        )

        # --------------------------------------------------------
        # Stage 2 — Structuring + chunking
        # --------------------------------------------------------

        print("\n" + "=" * 60)
        print("STAGE 2 — STRUCTURING + CHUNKING")
        print("=" * 60)

        s2_start = time.perf_counter()

        documents = group_pages(pages, predictions, probabilities)

        chunks = build_chunks(
            documents,
            max_chars=self._max_chars,
            overlap_chars=self._overlap_chars,
        )

        s2_elapsed = time.perf_counter() - s2_start

        print(
            f"Documents:  {len(documents):,}\n"
            f"Chunks:     {len(chunks):,}\n"
            f"Time:       {s2_elapsed:.2f}s"
        )

        # --------------------------------------------------------
        # Stage 3 — Build temporary index + retrieve
        # --------------------------------------------------------

        print("\n" + "=" * 60)
        print("STAGE 3 — INDEX + RETRIEVE")
        print("=" * 60)

        s3_start = time.perf_counter()

        # Enrich chunks with text representations
        for chunk in chunks:
            chunk["index_text"] = chunk_index_text(chunk)
            chunk["dense_text"] = chunk_dense_text(chunk)
            chunk["text_hash"] = text_fingerprint(chunk["text"])

        # BM25
        bm25_corpus = [
            tokenize(chunk["index_text"]) for chunk in chunks
        ]
        bm25 = BM25Okapi(bm25_corpus)

        # FAISS
        model = self._get_embed_model()

        passage_texts = [
            f"passage: {chunk['dense_text'] or chunk['index_text']}"
            for chunk in chunks
        ]

        embeddings = model.encode(
            passage_texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(chunks) > 500,
        ).astype("float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        reranker = (
            self._get_reranker() if self.enable_reranker else None
        )

        raw_results = hybrid_search(
            query=query,
            model=model,
            index=index,
            bm25=bm25,
            metadata=chunks,
            top_k=top_k,
            candidate_k=min(self._candidate_k, len(chunks)),
            reranker=reranker,
        )

        s3_elapsed = time.perf_counter() - s3_start
        total_elapsed = s1_elapsed + s2_elapsed + s3_elapsed

        print(
            f"Indexed:    {len(chunks):,} chunks\n"
            f"Time:       {s3_elapsed:.2f}s\n"
            f"Total:      {total_elapsed:.2f}s"
        )

        return {
            "query": query,
            "latency_ms": round(total_elapsed * 1000, 1),
            "stage1_boundaries": boundary_count,
            "stage2_documents": len(documents),
            "stage2_chunks": len(chunks),
            "results": [_format_result(r) for r in raw_results],
        }


# ============================================================
# CONVENIENCE ENTRY POINT
# ============================================================

def main():
    """
    Minimal demo — benchmark mode, one query against LONG corpus.

    Run:
        python pipeline.py
    """
    import json

    pipeline = DocumentPacketPipeline(mode="benchmark")

    result = pipeline.query(
        query="Welke informatieplicht geldt er voor MoU's?",
        config="long",
        top_k=5,
    )

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
