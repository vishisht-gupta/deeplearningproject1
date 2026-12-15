from __future__ import annotations

from typing import Sequence

from app.retrieval.embeddings import Embedder
from app.retrieval.types import ScoredChunk
from app.retrieval.vector_store import VectorStore
from app.storage.document_store import DocumentStore


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, documents: DocumentStore) -> None:
        self.embedder = embedder
        self.store = store
        self.documents = documents

    def search(self, query: str, top_k: int, document_ids: Sequence[str] | None = None) -> list[ScoredChunk]:
        if document_ids is not None and not document_ids:
            return []  # a tenant with no documents: nothing to search (and Pinecone rejects `$in: []`)
        vector = self.embedder.embed_query(query)
        # over-fetch a little: ids unknown to the DocumentStore (stale vectors) are dropped
        matches = self.store.query(vector, top_k + 5, document_ids)
        results: list[ScoredChunk] = []
        for chunk_id, score in matches:
            chunk = self.documents.get_chunk(chunk_id)
            if chunk is None or (document_ids is not None and chunk.document_id not in document_ids):
                continue
            results.append(ScoredChunk(chunk=chunk, score=score, sources=("dense",)))
            if len(results) >= top_k:
                break
        return results
