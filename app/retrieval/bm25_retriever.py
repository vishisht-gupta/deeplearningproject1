# Persistent, document-aware BM25.
#
# The corpus lives in the DocumentStore (persisted, supports incremental
# ingestion and deletion). The in-memory BM25 index is rebuilt lazily whenever
# the store's ``corpus_version`` changes – including changes made by another
# worker process. Rebuilding is O(corpus) and takes milliseconds for a few
# thousand chunks, so persisting the index itself is not worth the complexity
# at this scale.

from __future__ import annotations

import re
import threading
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from app.retrieval.types import ScoredChunk
from app.storage.document_store import DocumentStore

_TOKEN = re.compile(r"[a-z0-9]+(?:['.][a-z0-9]+)*")
STOPWORDS = frozenset(
    (
        "a an the and or but if of to in on at by for with from as is are was were be been being\n"
        "    this that these those it its into than then there their them they what which who whom whose\n"
        "    how why when where do does did can could should would will shall may might must about over\n"
        "    under between also not no so such very just i you he she we our your me my his her"
    ).split()
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN.findall(text.lower()) if tok not in STOPWORDS]


class BM25Retriever:
    def __init__(self, documents: DocumentStore) -> None:
        self.documents = documents
        self._lock = threading.Lock()
        self._version = -1
        self._chunks = []
        self._doc_ids = np.array([], dtype=object)
        self._bm25: BM25Okapi | None = None

    def _ensure_index(self) -> None:
        self.documents.reload_if_changed()
        if self._version == self.documents.corpus_version:
            return
        with self._lock:
            if self._version == self.documents.corpus_version:
                return
            chunks = self.documents.all_chunks()
            corpus = [tokenize(c.embedding_text()) or ["∅"] for c in chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None
            self._chunks = chunks
            self._doc_ids = np.array([c.document_id for c in chunks], dtype=object)
            self._version = self.documents.corpus_version

    def search(self, query: str, top_k: int, document_ids: Sequence[str] | None = None) -> list[ScoredChunk]:
        self._ensure_index()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        if document_ids is not None:
            scores = np.where(np.isin(self._doc_ids, list(document_ids)), scores, 0.0)
        order = np.argsort(-scores)[:top_k]
        return [
            ScoredChunk(chunk=self._chunks[i], score=float(scores[i]), sources=("bm25",))
            for i in order
            if scores[i] > 0
        ]
