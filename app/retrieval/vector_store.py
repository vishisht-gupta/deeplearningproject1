# Vector store backends behind one interface.
#
# * ``PineconeVectorStore`` – production backend (your existing index).
# * ``LocalVectorStore``    – persistent NumPy store for local dev, tests and
#                             retrieval experiments, so nothing pollutes Pinecone.
#
# Search returns chunk ids + scores only; chunk text always comes from the
# DocumentStore, so a stale vector can never produce an un-citable chunk.

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from app.ingestion.metadata import Chunk


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None: ...

    def query(
        self, embedding: np.ndarray, top_k: int, document_ids: Sequence[str] | None = None
    ) -> list[tuple[str, float]]: ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...

    def health(self) -> dict: ...


class LocalVectorStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else None
        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._doc_ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
            self._load()

    def _load(self) -> None:
        meta, vectors = self.root / "ids.json", self.root / "vectors.npy"
        if meta.exists() and vectors.exists():
            data = json.loads(meta.read_text())
            self._ids, self._doc_ids = data["ids"], data["document_ids"]
            self._matrix = np.load(vectors)

    def _save(self) -> None:
        if not self.root:
            return
        np.save(self.root / "vectors.npy", self._matrix)
        (self.root / "ids.json").write_text(json.dumps({"ids": self._ids, "document_ids": self._doc_ids}))

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not len(chunks):
            return
        with self._lock:
            existing = {cid: i for i, cid in enumerate(self._ids)}
            new_rows, new_ids, new_docs = [], [], []
            matrix = self._matrix if self._matrix.size else np.zeros((0, embeddings.shape[1]), np.float32)
            for chunk, vector in zip(chunks, embeddings):
                if chunk.chunk_id in existing:
                    matrix[existing[chunk.chunk_id]] = vector
                else:
                    new_rows.append(vector)
                    new_ids.append(chunk.chunk_id)
                    new_docs.append(chunk.document_id)
            if new_rows:
                matrix = np.vstack([matrix, np.asarray(new_rows, dtype=np.float32)])
            self._matrix = matrix
            self._ids += new_ids
            self._doc_ids += new_docs
            self._save()

    def query(self, embedding, top_k, document_ids=None):
        with self._lock:
            if not self._ids:
                return []
            scores = self._matrix @ np.asarray(embedding, dtype=np.float32)
            if document_ids is not None:
                allowed = set(document_ids)
                mask = np.array([d in allowed for d in self._doc_ids])
                scores = np.where(mask, scores, -np.inf)
            k = min(top_k, len(self._ids))
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx])]
            return [(self._ids[i], float(scores[i])) for i in idx if np.isfinite(scores[i])]

    def delete(self, chunk_ids):
        with self._lock:
            drop = set(chunk_ids)
            keep = [i for i, cid in enumerate(self._ids) if cid not in drop]
            self._ids = [self._ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._matrix = self._matrix[keep] if self._matrix.size else self._matrix
            self._save()

    def health(self) -> dict:
        return {"backend": "local", "vectors": len(self._ids), "ok": True}


class PineconeVectorStore:
    UPSERT_BATCH = 100
    DELETE_BATCH = 1000

    def __init__(self, api_key: str, index_name: str, namespace: str = "") -> None:
        from pinecone import Pinecone

        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)
        self.index_name = index_name
        self.namespace = namespace

    def upsert(self, chunks, embeddings):
        vectors = [
            {"id": c.chunk_id, "values": v.tolist(), "metadata": c.vector_metadata()}
            for c, v in zip(chunks, embeddings)
        ]
        for i in range(0, len(vectors), self.UPSERT_BATCH):
            # Errors propagate: a half-written document must not be silently
            # marked as ingested (v1 printed and skipped failed batches).
            self._index.upsert(vectors=vectors[i : i + self.UPSERT_BATCH], namespace=self.namespace)

    def query(self, embedding, top_k, document_ids=None):
        kwargs = {}
        if document_ids is not None:
            kwargs["filter"] = {"document_id": {"$in": list(document_ids)}}
        result = self._index.query(
            vector=np.asarray(embedding).tolist(),
            top_k=top_k,
            include_metadata=False,
            namespace=self.namespace,
            **kwargs,
        )
        matches = getattr(result, "matches", None) or result.get("matches", [])
        out = []
        for match in matches:
            mid = getattr(match, "id", None) or match["id"]
            score = getattr(match, "score", None)
            out.append((mid, float(score if score is not None else match["score"])))
        return out

    def delete(self, chunk_ids):
        ids = list(chunk_ids)
        for i in range(0, len(ids), self.DELETE_BATCH):
            self._index.delete(ids=ids[i : i + self.DELETE_BATCH], namespace=self.namespace)

    def health(self) -> dict:
        stats = self._index.describe_index_stats()
        dimension = getattr(stats, "dimension", None)
        if dimension is None and isinstance(stats, dict):
            dimension = stats.get("dimension")
        return {"backend": "pinecone", "index": self.index_name, "dimension": dimension, "ok": True}
