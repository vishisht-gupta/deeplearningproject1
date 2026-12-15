FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    MALLOC_ARENA_MAX=2

WORKDIR /app
# tesseract-ocr: OCR for scanned PDF pages (used automatically when present; OCR_BACKEND=off disables it)
RUN apt-get update && apt-get install -y --no-install-recommends curl tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Default image: embeddings and reranking through the Jina AI API (set JINA_API_KEY), no PyTorch,
# small enough for a 512 MB free instance (Render).
# Local BGE models instead (~3 GB RAM):  docker build --build-arg LOCAL_MODELS=true -t documind .
ARG LOCAL_MODELS=false
COPY requirements.txt .
RUN if [ "$LOCAL_MODELS" = "true" ]; then pip install -r requirements.txt; \
    else grep -vE '^(torch|sentence-transformers|--extra-index-url)' requirements.txt > /tmp/requirements-api.txt \
         && pip install -r /tmp/requirements-api.txt; fi

COPY app ./app
COPY static ./static
COPY evaluation ./evaluation
COPY scripts ./scripts
COPY demo ./demo

RUN useradd --create-home --uid 1000 documind \
    && mkdir -p data/uploads data/processed .cache \
    && chown -R documind /app
USER documind

# With LOCAL_MODELS=true, bake the models into the image so restarts do not download them
RUN if [ "$LOCAL_MODELS" = "true" ]; then python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-large-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"; fi

EXPOSE 8005
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8005}/api/health" || exit 1

# One worker: state and (local) models live in process memory. Scale with replicas.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8005} --workers 1"]
