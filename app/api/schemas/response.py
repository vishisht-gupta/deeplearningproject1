from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class Citation(BaseModel):
    source_id: str
    document_id: str
    document_name: str
    page: int
    section: str | None = None
    chunk_id: str
    modality: str = "text"
    quoted_evidence: str
    supported: bool = True
    score: float | None = None
    image_url: str | None = None


class LegacySource(BaseModel):
    doc_name: str
    page: int
    doc_id: str


class Verification(BaseModel):
    passed: bool
    coverage: float
    supported_ratio: float
    invalid_citations: list[str] = []
    unsupported_claims: list[str] = []
    uncited_claims: list[str] = []
    reasons: list[str] = []


class QueryResponse(BaseModel):
    answer: str
    status: str
    query_type: str | None = None
    citations: list[Citation] = []
    sources: list[LegacySource] = []  # v1 frontend compatibility
    verification: Verification | None = None
    usage: dict[str, int] = {}
    retrieval: dict[str, Any] = {}
    attempts: dict[str, int] = {}
    timings_ms: dict[str, float] = {}
    trace: list[str] = []
    conversation_id: str
    cached: bool = False
    latency_ms: float = 0.0
    request_id: str | None = None
    model: str | None = None  # model that wrote the answer
    fallback_used: bool = False  # True when LLM_MODEL was unavailable and a fallback model answered


class VisualPage(BaseModel):
    page: int
    explanation: str | None = None
    image_url: str | None = None
    error: str | None = None


class IngestResponse(BaseModel):
    document_id: str
    document_name: str
    total_pages: int
    total_chunks: int
    image_chunks: int
    already_ingested: bool
    visual_pages: list[VisualPage] = []
    results: list[VisualPage] = []  # v1 frontend compatibility (same as visual_pages)
    warnings: list[str] = []
    timings_ms: dict[str, float] = {}


class DocumentOut(BaseModel):
    document_id: str
    document_name: str
    page_count: int
    chunk_count: int
    image_chunk_count: int
    strategy: str
    embedding_model: str
    created_at: str
    shared: bool = False  # a read-only demo document every visitor can ask about (public mode)
