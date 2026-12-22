# syntax=docker/dockerfile:1

# --- Stage 1: Build clean production virtual environment ---
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry in system Python so Poetry's own dependencies stay out of /opt/venv
RUN /usr/local/bin/pip install --no-cache-dir "poetry>=2.1,<2.2" \
    && python -m venv /opt/venv

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml poetry.lock* ./
RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-root \
    && pip install --no-cache-dir gunicorn flask rank-bm25


# --- Stage 2: Minimal non-root production runtime ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface \
    FLASK_ENV=production \
    RAG_PREWARM=true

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

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5)" || exit 1

# Keep 1 worker with threads so only one LLM + embedding model copy stays in memory while serving SSE streams.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--worker-class", "gthread", "--timeout", "300", "--graceful-timeout", "30", "--access-logfile", "-", "--error-logfile", "-", "app:app"]
