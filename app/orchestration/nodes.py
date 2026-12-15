# Graph nodes. Each node takes the state and returns a partial update.
#
# | node      | responsibility                                         |
# |-----------|--------------------------------------------------------|
# | analyze   | classify intent, plan retrieval (QueryRouter)           |
# | retrieve  | hybrid search + RRF + rerank + context assembly         |
# | grade     | deterministic evidence-quality grade from rerank scores |
# | rewrite   | improve a weak query (keyword rewrite, optional LLM)    |
# | generate  | grounded answer with [S#] citations (or degraded mode)  |
# | verify    | structural / evidence / coverage verification           |
# | refuse    | out-of-scope answer without spending an LLM call        |
# | finalize  | clean answer, build citations, set status               |

from __future__ import annotations

import asyncio
import dataclasses
import functools
import time

from app.config import Settings
from app.generation.answer_generator import AnswerGenerator, extractive_fallback
from app.generation.llm_client import LLMUsage, ResilientLLMClient
from app.generation.prompt_builder import (
    REFUSAL_TEXT,
    build_decomposition_messages,
    build_rewrite_messages,
    parse_sub_questions,
)
from app.infrastructure.errors import describe_error
from app.observability.logger import get_logger
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_router import QueryRouter, QueryType, keyword_rewrite, plan_from_parts
from app.verification.answer_validator import AnswerValidator, VerificationReport, build_citations, clean_answer
from app.verification.citation_checker import normalize_citations
from app.verification.output_guard import guard_output

from .state import RAGState

log = get_logger(__name__)


def timed(name: str):
    # Record node latency (accumulated when a node runs more than once) and a trace entry.

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(self, state: RAGState) -> dict:
            start = time.perf_counter()
            update = await fn(self, state)
            elapsed = round((time.perf_counter() - start) * 1000, 1)
            timings = dict(state.get("timings") or {})
            timings[f"{name}_ms"] = round(timings.get(f"{name}_ms", 0.0) + elapsed, 1)
            timings.update(update.pop("_timings", {}))
            trace = list(state.get("trace") or []) + [update.pop("_trace", name)]
            return {**update, "timings": timings, "trace": trace}

        return wrapper

    return decorator


class RAGNodes:
    def __init__(
        self,
        router: QueryRouter,
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        validator: AnswerValidator,
        settings: Settings,
        rewrite_llm: ResilientLLMClient | None = None,
    ) -> None:
        self.router = router
        self.retriever = retriever
        self.generator = generator
        self.validator = validator
        self.s = settings
        self.rewrite_llm = rewrite_llm

    # nodes
    @timed("analyze")
    async def analyze(self, state: RAGState) -> dict:
        plan = self.router.plan(state["query"], state.get("history"))
        update: dict = {}
        how = ""
        if (self.s.enable_llm_decomposition and self.rewrite_llm is not None and self.rewrite_llm.configured
                and plan.query_type in (QueryType.SIMPLE, QueryType.TECHNICAL)
                and len(state["query"].split()) >= self.s.decomposition_min_words):
            try:  # the rules found one question; ask the LLM whether it is really several
                response = await self.rewrite_llm.complete(build_decomposition_messages(plan.query),
                                                           temperature=0.0, max_tokens=200)
                usage = state.get("usage") or LLMUsage()
                usage.add(response.usage)
                update["usage"] = usage
                split = plan_from_parts(plan, parse_sub_questions(response.text))
                if split is not plan:
                    plan, how = split, "(llm)"
            except Exception as exc:  # decomposition is an optimisation: never fail the request over it
                log.warning("llm_decomposition_failed", extra={"fields": {"error": type(exc).__name__}})
        return {**update, "plan": plan, "_trace": f"analyze:{plan.query_type.value}{how}"}

    @timed("retrieve")
    async def retrieve(self, state: RAGState) -> dict:
        result = await asyncio.to_thread(self.retriever.retrieve, state["plan"], state.get("document_ids"))
        timings = {f"retrieval_{k}_ms": v for k, v in result.timings_ms.items()}
        return {
            "retrieval": result,
            "contexts": result.contexts,
            "_timings": timings,
            "_trace": f"retrieve:{len(result.candidates)}->{len(result.contexts)}",
        }

    @timed("grade")
    async def grade(self, state: RAGState) -> dict:
        result = state["retrieval"]
        if not result.contexts:
            grade = "none"
        elif result.top_score is None or state["plan"].hierarchical:
            grade = "good"  # rerank disabled/failed or summary request
        elif result.top_score >= self.s.retrieval_good_score:
            grade = "good"
        elif result.top_score >= self.s.retrieval_min_score:
            grade = "weak"
        else:
            grade = "none"
        return {"grade": grade, "_trace": f"grade:{grade}"}

    @timed("rewrite")
    async def rewrite(self, state: RAGState) -> dict:
        plan = state["plan"]
        current = plan.retrieval_queries[0]
        rewritten = None
        rewrite_usage = None
        if self.s.enable_llm_query_rewrite and self.rewrite_llm is not None and self.rewrite_llm.configured:
            try:
                response = await self.rewrite_llm.complete(build_rewrite_messages(current), max_tokens=60)
                rewritten = response.text.strip().strip('"')
                usage = state.get("usage") or LLMUsage()
                usage.add(response.usage)
                rewrite_usage = usage
            except Exception as exc:
                log.warning("llm_rewrite_failed", extra={"fields": {"error": type(exc).__name__}})
        if not rewritten:
            rewritten = keyword_rewrite(current)
        extra = {"usage": rewrite_usage} if rewrite_usage is not None else {}
        new_plan = dataclasses.replace(
            plan,
            retrieval_queries=[rewritten, *plan.retrieval_queries[1:]],
            rerank_queries=list(dict.fromkeys([*plan.rerank_queries, rewritten])),
        )
        return {**extra, "plan": new_plan, "rewrite_count": state.get("rewrite_count", 0) + 1}

    @timed("generate")
    async def generate(self, state: RAGState) -> dict:
        usage = state.get("usage") or LLMUsage()
        try:
            response = await self.generator.generate(
                state["query"],
                state["contexts"],
                state.get("history") or [],
                state["plan"].query_type,
                feedback=state.get("feedback"),
                history_summary=state.get("history_summary") or [],
            )
        except Exception as exc:
            log.error("generation_failed", extra={"fields": {"error": type(exc).__name__}})
            return {
                "answer": extractive_fallback(state["contexts"], query=state["query"]),
                "llm_failed": True,
                "error": type(exc).__name__,
                "error_detail": describe_error(exc),  # kept in graph state for evaluation logs, not returned by the API
                "generation_count": state.get("generation_count", 0) + 1,
                "_trace": "generate:degraded",
            }
        usage.add(response.usage)
        return {
            "answer": normalize_citations(response.text),
            "usage": usage,
            "llm_failed": False,
            "model_used": response.model,
            "fallback_used": response.fallback_used,
            "generation_count": state.get("generation_count", 0) + 1,
            "_timings": {"llm_ms": round((state.get("timings") or {}).get("llm_ms", 0.0) + response.latency_ms, 1)},
            "_trace": f"generate:{response.usage.total_tokens}tok" + (f"(fallback:{response.model})" if response.fallback_used else ""),
        }

    @timed("verify")
    async def verify(self, state: RAGState) -> dict:
        report = await asyncio.to_thread(self.validator.validate, state["answer"], state["contexts"])
        return {
            "report": report,
            "feedback": None if report.passed else report.feedback(),
            "_trace": "verify:pass" if report.passed else f"verify:fail({','.join(report.reasons)})",
        }

    @timed("refuse")
    async def refuse(self, state: RAGState) -> dict:
        return {
            "answer": REFUSAL_TEXT,
            "contexts": [],
            "report": VerificationReport(passed=True, is_refusal=True),
            "status": "no_answer",
        }

    @timed("finalize")
    async def finalize(self, state: RAGState) -> dict:
        contexts = state.get("contexts") or []
        report = state.get("report")
        if report is None:  # degraded path skipped verification
            report = await asyncio.to_thread(self.validator.validate, state["answer"], contexts)
        if report.is_refusal:
            status = "no_answer"
        elif state.get("llm_failed"):
            status = "degraded"
        else:
            status = "answered" if report.passed else "answered_with_warnings"
        answer = clean_answer(state["answer"], report, self.s.verification_mode) or REFUSAL_TEXT
        answer, removed = guard_output(answer, contexts)  # no injected images/links that could leak data
        if removed:
            log.warning("output_guard_removed", extra={"fields": {"items": len(removed)}})
        return {
            "answer": answer,
            "guard_removed": removed,
            "report": report,
            "citations": [] if report.is_refusal else build_citations(report, contexts),
            "status": status,
            "_trace": f"finalize:{status}",
        }

    # routing
    def route_after_grade(self, state: RAGState) -> str:
        grade = state["grade"]
        if grade == "good":
            return "generate"
        if state.get("rewrite_count", 0) < self.s.max_query_rewrites:
            return "rewrite"
        return "generate" if grade == "weak" else "refuse"

    def route_after_generate(self, state: RAGState) -> str:
        if state.get("llm_failed"):
            # LLM down: showing the passages is only useful when retrieval was confident.
            # After a weak retrieval they are most likely off-topic, so say "not found" instead.
            return "finalize" if state.get("grade") == "good" else "refuse"
        return "verify"

    def route_after_verify(self, state: RAGState) -> str:
        report = state["report"]
        if report.passed or state.get("generation_count", 0) >= self.s.max_generations:
            return "finalize"
        return "generate"
