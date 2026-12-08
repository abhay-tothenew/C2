FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    CORPUS_DIR=/app/ingested_files/sample_docs \
    DATA_DIR=/app/data \
    AUDIT_LOG_PATH=/app/logs/audit.jsonl \
    KSA_STATE_DIR=/state

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ska ./ska
COPY scripts/gen_keys.py ./scripts/gen_keys.py
COPY ingested_files/sample_docs ./ingested_files/sample_docs

# Bake the embedding model, the reranker and the index into the image (needs network once, at build time).
RUN python -m ska.warmup

# Run as an unprivileged user; /app/logs is a volume the app may write to.
RUN useradd --system --uid 10001 --no-create-home app \
    && mkdir -p /app/logs /state \
    && chown -R app:app /app/data /app/logs
USER app

EXPOSE 8000 8765
CMD ["uvicorn", "ska.api:app", "--host", "0.0.0.0", "--port", "8000"]
