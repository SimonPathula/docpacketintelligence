# DocPacket Intelligence

An end-to-end Document Packet Intelligence System that automatically splits long document packets, detects structures, and performs hybrid semantic retrieval.

This project was built to demonstrate an engineering-led approach to document intelligence, focusing on reproducibility, resource efficiency, and clear separation of concerns.

## System Capabilities

1. **Document Boundary Detection**: Uses a fine-tuned XLM-RoBERTa classifier to identify document boundaries within a stream of pages.
2. **Document Structuring**: Groups pages, extracts lightweight semantic structures (headings, paragraphs, lists, tables), and generates retrieval-ready chunks.
3. **Evidence Retrieval**: Uses a hybrid search architecture (BM25 + multilingual-e5-small) combined with Reciprocal Rank Fusion (RRF), optionally reranked via a cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`).

---

## 🚀 Quick Start (Docker)

The easiest way to reproduce the pipeline is via Docker. The container automatically downloads the Stage 1 boundary model and the pre-built Stage 3 retrieval indexes from Hugging Face Hub on first run.

### Prerequisites

- Docker and Docker Compose

### Run Inference/Benchmark (CPU)

```bash
docker compose up docpacket
```

### Run Inference/Benchmark (GPU)

If you have an NVIDIA GPU and the nvidia-container-toolkit installed:

```bash
docker compose --profile gpu up docpacket-gpu
```

The container will execute `pipeline.py` which runs a benchmark query against the retrieval corpus and prints the results.

---

## 💻 Manual Setup (Python)

If you prefer to run the code directly on your host machine:

### 1. Requirements

- Python 3.12+
- (Optional but recommended) A virtual environment

### 2. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note**: `requirements.txt` is configured to install PyTorch with CUDA 12.6 support by default. If you are on a CPU-only machine, edit the file as instructed in its header.

### 3. Execution

You can run the main orchestrator, which automatically downloads the required models and indexes into `~/.cache/huggingface` and `stage_03/indexes/` if they are missing.

```bash
python pipeline.py
```

---

## 🏗️ Architecture

The pipeline is split into three distinct, reproducible stages. For a visual representation, see [architecture.md](architecture.md).

1. **Stage 1 (`stage_01/`)**: A fine-tuned XLM-R sequence classification model that evaluates adjacent page transitions and predicts boundary probabilities.
2. **Stage 2 (`stage_02/`)**: Groups page streams into logical documents, applies heuristic structuring rules to the OCR text, and splits the content into overlapping chunks (default 800 chars / 150 overlap).
3. **Stage 3 (`stage_03/`)**: A hybrid retrieval engine. The corpus is indexed using both `rank-bm25` (sparse) and FAISS `IndexFlatIP` (dense embeddings via `multilingual-e5-small`). Queries are fused using RRF.

## ⚙️ Configuration

The pipeline behavior is controlled by a central configuration file located at `configs/config.yaml`. Here you can configure chunk sizes, embedding models, retrieval `top_k`, and batch sizes.
