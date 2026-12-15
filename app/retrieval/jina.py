from __future__ import annotations

import random
import time
from typing import Sequence

import httpx
import numpy as np

from app.observability.logger import get_logger
from app.observability.metrics import metrics

log = get_logger(__name__)

# Hosted embedding and reranking through the Jina AI API (MODEL_PROVIDER=jina).
# The server then needs no PyTorch or model downloads, so it fits a 512 MB free instance.
API_BASE = "https://api.jina.ai/v1"


class JinaAPIError(RuntimeError):
    pass


class _JinaClient:
    def __init__(self, api_key: str, timeout_s: float = 60.0, max_retries: int = 4, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(
            base_url=API_BASE,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            transport=transport,
        )
        self.max_retries = max_retries

    def post(self, path: str, payload: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post(path, json=payload)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise JinaAPIError(f"Jina API unreachable: {type(exc).__name__}") from exc
                time.sleep(min(2 ** attempt, 20) + random.random())
                continue
            if response.status_code == 200:
                body = response.json()
                tokens = (body.get("usage") or {}).get("total_tokens")
                if tokens:
                    metrics.inc("jina_tokens_total", tokens, endpoint=path.strip("/"))
                return body
            # 429 = rate limit (free key: 100 requests / 100k tokens per minute); 5xx = provider trouble
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                wait = response.headers.get("retry-after")
                delay = float(wait) if wait and wait.replace(".", "", 1).isdigit() else min(2 ** (attempt + 2), 30)
                log.warning("jina_retry", extra={"fields": {"status": response.status_code, "delay_s": delay}})
                time.sleep(delay + random.random())
                continue
            detail = response.text[:300]
            if response.status_code in (401, 402, 403):
                detail = "invalid JINA_API_KEY or no tokens left on it (top up at jina.ai)"
            raise JinaAPIError(f"Jina API {path} failed with HTTP {response.status_code}: {detail}")
        raise JinaAPIError(f"Jina API {path} failed after {self.max_retries} retries")


class JinaEmbedder:
    def __init__(self, api_key: str, model_name: str = "jina-embeddings-v3", dimension: int = 1024,
                 batch_size: int = 64, transport: httpx.BaseTransport | None = None) -> None:
        self.model_name = model_name
        self._dimension = dimension
        self.batch_size = batch_size
        self._client = _JinaClient(api_key, transport=transport)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        payload = {"model": self.model_name, "input": texts, "task": task, "normalized": True,
                   "embedding_type": "float", "dimensions": self._dimension}
        body = self._client.post("/embeddings", payload)
        rows = sorted(body["data"], key=lambda r: r["index"])
        if len(rows) != len(texts):
            raise JinaAPIError(f"expected {len(texts)} embeddings, got {len(rows)}")
        vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        parts = [self._embed(texts[i : i + self.batch_size], "retrieval.passage") for i in range(0, len(texts), self.batch_size)]
        return np.vstack(parts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "retrieval.query")[0]


class JinaReranker:
    def __init__(self, api_key: str, model_name: str = "jina-reranker-v2-base-multilingual",
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model_name = model_name
        self._client = _JinaClient(api_key, transport=transport)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        texts = list(texts)
        if not texts:
            return []
        body = self._client.post(
            "/rerank",
            {"model": self.model_name, "query": query, "documents": texts, "top_n": len(texts), "return_documents": False},
        )
        scores = [0.0] * len(texts)
        for row in body["results"]:
            scores[row["index"]] = float(row["relevance_score"])
        return scores
