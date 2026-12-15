FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app
# tesseract-ocr: OCR for scanned PDF pages (used automatically when present; OCR_BACKEND=off disables it)
RUN apt-get update && apt-get install -y --no-install-recommends curl tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY static ./static
COPY evaluation ./evaluation
COPY scripts ./scripts
COPY demo ./demo

RUN useradd --create-home --uid 1000 documind \
    && mkdir -p data/uploads data/processed .cache \
    && chown -R documind /app
USER documind

# Bake the embedding + reranker models into the image (faster cold starts):
#   docker build --build-arg PRELOAD_MODELS=true -t documind .
ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-large-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"; fi

EXPOSE 8005
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8005}/api/health" || exit 1

# One worker: models are held in memory per process. Scale with replicas.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8005} --workers 1"]
