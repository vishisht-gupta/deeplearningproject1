from __future__ import annotations

from dataclasses import dataclass, field

from app.ingestion.metadata import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float | None = None
    sources: tuple[str, ...] = ()  # which retrievers found it: dense / bm25 / overview


@dataclass
class ContextItem:
    # One numbered source block shown to the LLM and cited as [S<n>].

    source_id: str
    chunk: Chunk
    text: str  # chunk text, or the parent section in parent-child mode
    score: float | None = None


@dataclass
class RetrievalResult:
    candidates: list[ScoredChunk] = field(default_factory=list)  # after fusion
    reranked: list[ScoredChunk] = field(default_factory=list)  # final ranked list
    contexts: list[ContextItem] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    top_score: float | None = None
    rerank_failed: bool = False
