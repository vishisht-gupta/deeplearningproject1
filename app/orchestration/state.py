from __future__ import annotations

from typing import Any, TypedDict

from app.generation.llm_client import LLMUsage
from app.retrieval.query_router import QueryPlan
from app.retrieval.types import ContextItem, RetrievalResult
from app.verification.answer_validator import VerificationReport


class RAGState(TypedDict, total=False):
    # inputs
    query: str
    tenant: str
    session_id: str
    document_ids: list[str] | None
    history: list[dict]
    history_summary: list[str]
    # working state
    plan: QueryPlan
    retrieval: RetrievalResult
    contexts: list[ContextItem]
    grade: str  # good | weak | none
    rewrite_count: int
    generation_count: int
    feedback: str | None
    llm_failed: bool
    # outputs
    answer: str
    report: VerificationReport
    citations: list[dict]
    status: str  # answered | answered_with_warnings | no_answer | degraded
    usage: LLMUsage
    timings: dict[str, float]
    trace: list[str]
    error: str | None
    error_detail: str | None
    model_used: str | None  # the model that wrote the answer (differs from LLM_MODEL after a fallback)
    fallback_used: bool
    guard_removed: list[str]  # links/images the output guard stripped (possible injection)
    extra: dict[str, Any]
