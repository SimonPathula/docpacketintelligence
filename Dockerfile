# ============================================================
# DocPacket Intelligence — Dockerfile
#
# Builds a reproducible container that:
#   1. Installs all Python dependencies
#   2. Downloads the Stage 1 model from Hugging Face Hub
#   3. Downloads Stage 3 indexes from Hugging Face Hub
#      (or mounts them as a volume for offline use)
#
# Build:
#   docker build -t docpacket-intelligence .
#
# Run (benchmark query):
#   docker run --rm \
#     -e HF_TOKEN=<your_token> \       # only needed if repos are private
#     docpacket-intelligence
#
# Run with GPU:
#   docker run --rm --gpus all \
#     -e HF_TOKEN=<your_token> \
#     docpacket-intelligence
#
# Run with pre-downloaded indexes (skip HF download):
#   docker run --rm \
#     -v /path/to/local/indexes:/app/stage_03/indexes \
#     docpacket-intelligence
# ============================================================

FROM python:3.12-slim

# --------------------------------------------------------
# System dependencies
# --------------------------------------------------------

RUN apt-get update && apt-get install -y --no-install-recommends \
    # Required by faiss-cpu on Linux
    libgomp1 \
    # Required by some tokenizer builds
    libgcc-s1 \
    # Useful for debugging inside container
    curl \
 && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------------
# Set working directory
# --------------------------------------------------------

WORKDIR /app

# --------------------------------------------------------
# Install Python dependencies
# --------------------------------------------------------

COPY requirements.txt .

# Install CPU-only torch to keep image size manageable.
# For GPU support, use docker-compose.yml with the GPU variant.
RUN pip install --no-cache-dir \
    torch==2.11.0 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
  && pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------------
# Copy project source
# --------------------------------------------------------

# Copy only source — large model/index files are excluded
# by .dockerignore and downloaded at runtime from HF Hub.

COPY stage_01/ ./stage_01/
COPY stage_02/ ./stage_02/
COPY stage_03/ ./stage_03/
COPY configs/  ./configs/
COPY pipeline.py .

# --------------------------------------------------------
# Environment
# --------------------------------------------------------

# HF_TOKEN: set in docker run -e or docker-compose environment
# to access private repos (not needed for public repos).
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# HF cache inside the container
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface/transformers

# --------------------------------------------------------
# Default command — runs the benchmark demo
# --------------------------------------------------------

CMD ["python", "pipeline.py"]
