# syntax=docker/dockerfile:1

# --- Stage 1: Build clean CPU-only production virtual environment ---
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Install CPU-only PyTorch first in its own cached layer so CUDA/NVIDIA packages are never downloaded
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2.2"

# Install remaining Python dependencies into the same virtual environment
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Verify CPU-only PyTorch and all critical runtime imports
RUN python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); assert not torch.cuda.is_available()" \
    && python -c "import flask, gunicorn, sentence_transformers, transformers, accelerate, qdrant_client, rank_bm25, pymongo, dotenv, pydantic, tenacity; print('Runtime dependencies verified')"


# --- Stage 2: Minimal non-root production runtime ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface \
    FLASK_ENV=production \
    RAG_DEVICE=cpu \
    RAG_PREWARM=true \
    RAG_EXPAND_QUERIES=1 \
    RAG_MAX_NEW_TOKENS=512

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /bin/bash --create-home appuser \
    && mkdir -p /app/.cache/huggingface \
    && chown -R appuser:appgroup /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup app.py example_usage.py ./
COPY --chown=appuser:appgroup llm ./llm
COPY --chown=appuser:appgroup pipelines ./pipelines
COPY --chown=appuser:appgroup templates ./templates
COPY --chown=appuser:appgroup data ./data

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5)" || exit 1

# Keep 1 worker with threads so only one LLM + embedding model copy stays in memory on RAM-limited EC2.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--worker-class", "gthread", "--timeout", "300", "--graceful-timeout", "30", "--keep-alive", "5", "--access-logfile", "-", "--error-logfile", "-", "app:app"]
