# Request-level orchestration: validation, memory, cache, graph, logging, metrics.

from __future__ import annotations

import hashlib
import json
import time
from typing import AsyncIterator, Sequence

from app.config import SHARED_OWNER, Settings
from app.generation.answer_generator import extractive_fallback
from app.generation.llm_client import LLMUsage
from app.verification.citation_checker import normalize_citations
from app.generation.prompt_builder import REFUSAL_TEXT
from app.memory.cache import AnswerCache
from app.memory.conversation import ConversationMemory
from app.observability.logger import get_logger, request_id_var
from app.observability.metrics import metrics
from app.orchestration.graph import RAGPipeline, initial_state
from app.orchestration.state import RAGState
from app.retrieval.query_router import QueryRouter
from app.storage.document_store import DocumentStore

log = get_logger(__name__)
CACHEABLE_STATUSES = {"answered"}


class UnknownDocumentError(LookupError):
    pass


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


class QueryService:
    def __init__(
        self,
        pipeline: RAGPipeline,
        memory: ConversationMemory,
        cache: AnswerCache,
        documents: DocumentStore,
        router: QueryRouter,
        settings: Settings,
    ) -> None:
        self.pipeline = pipeline
        self.memory = memory
        self.cache = cache
        self.documents = documents
        self.router = router
        self.s = settings

    # helpers
    def _check_documents(self, document_ids: Sequence[str] | None, tenant: str = "default") -> list[str]:
        # Resolve the retrieval scope for a tenant.
        #
        # No ids → every document this tenant uploaded (possibly none, which
        # makes retrieval return nothing and the answer a refusal). Ids that
        # do not exist *or belong to another tenant* get the same 404, so the
        # API never reveals other tenants' documents.
        self.documents.reload_if_changed()
        shared = SHARED_OWNER if self.s.public_mode else None  # public demo: seed documents are readable by all
        if not document_ids:
            return [d.document_id for d in self.documents.visible_documents(tenant, shared)]
        unknown = [d for d in document_ids if not self.documents.is_visible_to(d, tenant, shared)]
        if unknown:
            raise UnknownDocumentError(f"unknown document id(s): {', '.join(unknown)}")
        return list(document_ids)

    async def _history(self, tenant: str, session_id: str) -> tuple[list[dict], list[str]]:
        try:
            return await self.memory.get_history(tenant, session_id)
        except Exception as exc:  # memory is best-effort
            log.warning("history_unavailable", extra={"fields": {"error": type(exc).__name__}})
            return [], []

    async def _remember(self, tenant: str, session_id: str, query: str, answer: str) -> None:
        try:
            await self.memory.append(tenant, session_id, query, answer)
        except Exception as exc:
            log.warning("history_save_failed", extra={"fields": {"error": type(exc).__name__}})

    def _cache_key(self, tenant, query, document_ids) -> str:
        return self.cache.make_key(
            tenant, query, document_ids, self.documents.corpus_version, self.s.llm_model, self.s.prompt_version
        )

    @staticmethod
    def _payload(state: RAGState, session_id: str) -> dict:
        report = state.get("report")
        retrieval = state.get("retrieval")
        usage: LLMUsage = state.get("usage") or LLMUsage()
        citations = state.get("citations") or []
        plan = state.get("plan")
        return {
            "answer": state.get("answer", REFUSAL_TEXT),
            "status": state.get("status", "no_answer"),
            "query_type": plan.query_type.value if plan else None,
            "citations": citations,
            "sources": [{"doc_name": c["document_name"], "page": c["page"], "doc_id": c["chunk_id"]} for c in citations],
            "verification": None
            if report is None
            else {
                "passed": report.passed,
                "coverage": report.coverage,
                "supported_ratio": report.supported_ratio,
                "invalid_citations": report.invalid_citations,
                "unsupported_claims": report.unsupported_claims,
                "uncited_claims": report.uncited_claims,
                "reasons": report.reasons,
            },
            "usage": {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
            "retrieval": {
                "candidates": len(retrieval.candidates) if retrieval else 0,
                "contexts": len(state.get("contexts") or []),
                "top_score": None if not retrieval or retrieval.top_score is None else round(retrieval.top_score, 4),
                "grade": state.get("grade"),
            },
            "attempts": {"rewrites": state.get("rewrite_count", 0), "generations": state.get("generation_count", 0)},
            "timings_ms": state.get("timings", {}),
            "trace": state.get("trace", []),
            "conversation_id": session_id,
            "cached": False,
            "model": state.get("model_used"),
            "fallback_used": bool(state.get("fallback_used")),
        }

    def _record(self, payload: dict, query: str, total_ms: float) -> None:
        timings = payload.get("timings_ms", {})
        retrieval = payload.get("retrieval", {})
        fields = {
            "request_id": request_id_var.get(),
            "query_sha": hashlib.sha256(query.encode()).hexdigest()[:12],  # never log the query text itself
            "query_chars": len(query),
            "query_type": payload.get("query_type"),
            "retrieval_latency_ms": timings.get("retrieve_ms"),
            "reranking_latency_ms": timings.get("retrieval_rerank_ms"),
            "llm_latency_ms": timings.get("llm_ms"),
            "total_latency_ms": total_ms,
            "tokens_input": payload["usage"]["prompt_tokens"],
            "tokens_output": payload["usage"]["completion_tokens"],
            "retrieved_chunks": retrieval.get("candidates"),
            "reranked_chunks": retrieval.get("contexts"),
            "retry_count": payload["attempts"]["rewrites"] + max(0, payload["attempts"]["generations"] - 1),
            "verification_passed": (payload.get("verification") or {}).get("passed"),
            "status": payload["status"],
            "cached": payload["cached"],
        }
        log.info("query_completed", extra={"fields": fields})
        metrics.inc("queries_total", status=payload["status"])
        metrics.observe("query_latency_ms", total_ms, cached=str(payload["cached"]).lower())
        if not payload["cached"]:
            for key in ("retrieve_ms", "retrieval_rerank_ms", "llm_ms", "verify_ms"):
                if timings.get(key) is not None:
                    metrics.observe(f"stage_{key}", timings[key])
            metrics.observe("tokens_per_answer", payload["usage"]["prompt_tokens"] + payload["usage"]["completion_tokens"])
            if payload.get("verification"):
                metrics.inc("verification_total", passed=str(payload["verification"]["passed"]).lower())

    # public API
    async def answer(
        self, query: str, session_id: str, document_ids: Sequence[str] | None = None, tenant: str = "default"
    ) -> dict:
        start = time.perf_counter()
        document_ids = self._check_documents(document_ids, tenant)
        history, summary = await self._history(tenant, session_id)
        follow_up = self.router.plan(query, history).is_follow_up
        key = None if follow_up else self._cache_key(tenant, query, document_ids)

        cached = await self.cache.get(key) if key else None
        if cached:
            payload = {**cached, "cached": True, "conversation_id": session_id}
        else:
            state = await self.pipeline.run(
                initial_state(
                    query,
                    tenant=tenant,
                    session_id=session_id,
                    document_ids=document_ids,
                    history=history,
                    history_summary=summary,
                )
            )
            payload = self._payload(state, session_id)
            if key and payload["status"] in CACHEABLE_STATUSES:
                await self.cache.set(key, payload)

        await self._remember(tenant, session_id, query, payload["answer"])
        total_ms = round((time.perf_counter() - start) * 1000, 1)
        payload["latency_ms"] = total_ms
        payload["request_id"] = request_id_var.get()
        self._record(payload, query, total_ms)
        return payload

    def stream(
        self, query: str, session_id: str, document_ids: Sequence[str] | None = None, tenant: str = "default"
    ) -> AsyncIterator[str]:
        # Validate eagerly (so bad requests get a 4xx, not a broken stream), then stream.
        return self._stream(query, session_id, self._check_documents(document_ids, tenant), tenant)

    async def _stream(
        self, query: str, session_id: str, document_ids: list[str] | None, tenant: str
    ) -> AsyncIterator[str]:
        # Server-sent events: ``meta`` → ``token``* → ``done`` (or ``error``).
        #
        # Verification runs after the stream completes; streamed answers are
        # annotated, never regenerated (the user has already seen the text).
        start = time.perf_counter()
        history, summary = await self._history(tenant, session_id)
        nodes = self.pipeline.nodes
        try:
            state, step = await self.pipeline.prepare(
                initial_state(
                    query, tenant=tenant, session_id=session_id, document_ids=document_ids,
                    history=history, history_summary=summary,
                )
            )
            yield _sse("meta", {"query_type": state["plan"].query_type.value, "grade": state["grade"],
                                "request_id": request_id_var.get()})
            if step == "refuse":
                state.update(await nodes.refuse(state))
                yield _sse("token", {"text": state["answer"]})
            else:
                usage = LLMUsage()
                parts: list[str] = []
                info: dict = {}
                llm_start = time.perf_counter()
                try:
                    async for token in nodes.generator.stream(
                        query, state["contexts"], usage, history, state["plan"].query_type, summary, info=info
                    ):
                        parts.append(token)
                        yield _sse("token", {"text": token})
                    timings = dict(state.get("timings") or {})
                    timings["llm_ms"] = round((time.perf_counter() - llm_start) * 1000, 1)
                    state.update({"answer": normalize_citations("".join(parts)), "usage": usage, "generation_count": 1,
                                  "timings": timings, "model_used": info.get("model"),
                                  "fallback_used": bool(info.get("fallback_used"))})
                    state.update(await nodes.verify(state))
                except Exception as exc:
                    if parts:
                        raise
                    state.update({"answer": extractive_fallback(state["contexts"], query=query), "llm_failed": True,
                                  "error": type(exc).__name__})
                    if nodes.route_after_generate(state) == "refuse":  # weak retrieval: no passages
                        state.update(await nodes.refuse(state))
                    yield _sse("token", {"text": state["answer"]})
            state.update(await nodes.finalize(state))
            payload = self._payload(state, session_id)
            await self._remember(tenant, session_id, query, payload["answer"])
            payload["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            payload["request_id"] = request_id_var.get()
            self._record(payload, query, payload["latency_ms"])
            yield _sse("done", payload)
        except Exception as exc:
            log.exception("stream_failed")
            metrics.inc("queries_total", status="error")
            yield _sse("error", {"message": "Something went wrong while answering.", "type": type(exc).__name__})

    async def clear_conversation(self, session_id: str, tenant: str = "default") -> None:
        await self.memory.clear(tenant, session_id)
