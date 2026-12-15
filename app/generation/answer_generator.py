from __future__ import annotations

import re
from typing import AsyncIterator, Sequence

from app.generation.llm_client import LLMResponse, LLMUsage, ResilientLLMClient
from app.generation.prompt_builder import REFUSAL_TEXT, build_messages
from app.retrieval.query_router import QueryType
from app.retrieval.types import ContextItem


class AnswerGenerator:
    def __init__(self, llm: ResilientLLMClient, max_history_turns: int = 3) -> None:
        self.llm = llm
        self.max_history_turns = max_history_turns

    def messages(self, query, contexts, history=(), query_type=QueryType.SIMPLE, feedback=None, history_summary=()):
        return build_messages(
            query,
            contexts,
            history,
            query_type,
            feedback=feedback,
            max_history_turns=self.max_history_turns,
            history_summary=history_summary,
        )

    async def generate(
        self,
        query: str,
        contexts: Sequence[ContextItem],
        history: Sequence[dict] = (),
        query_type: QueryType = QueryType.SIMPLE,
        feedback: str | None = None,
        history_summary: Sequence[str] = (),
    ) -> LLMResponse:
        messages = self.messages(query, contexts, history, query_type, feedback, history_summary)
        response = await self.llm.complete(messages)
        if response.truncated:
            # cut off at max_tokens (gpt-oss spends part of the budget on hidden reasoning): one retry with
            # twice the budget instead of verifying, and regenerating, a half-written answer
            first = response
            response = await self.llm.complete(messages, max_tokens=min(2 * self.llm.max_tokens, 8192))
            response.usage.add(first.usage)
            response.latency_ms = round(response.latency_ms + first.latency_ms, 1)
        return response

    def stream(
        self,
        query: str,
        contexts: Sequence[ContextItem],
        usage: LLMUsage,
        history: Sequence[dict] = (),
        query_type: QueryType = QueryType.SIMPLE,
        history_summary: Sequence[str] = (),
        info: dict | None = None,
    ) -> AsyncIterator[str]:
        return self.llm.stream(self.messages(query, contexts, history, query_type, None, history_summary), usage, info)


def is_refusal(answer: str) -> bool:
    normalized = answer.strip().lower()
    return normalized.startswith(REFUSAL_TEXT.lower()[:30]) or normalized.startswith("i don't have that information")


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the of in on at to for and or is are was were be by with what which who how when where why "
                  "does do did it its this that from as".split())


def _relevant_sentences(text: str, query: str, keep: int) -> str:
    # Up to `keep` sentences of a passage that share words with the question, in their original order.
    #
    # Quoting only these (not the whole passage) keeps unrelated sentences, such as
    # instructions planted in a document, out of the degraded answer. Returns "" when
    # no sentence shares a word with the question.
    terms = {w for w in _WORD.findall(query.lower()) if w not in _STOP}
    if not terms:
        return text
    sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    overlap = [len(terms & set(_WORD.findall(s.lower()))) for s in sentences]
    best = [i for i in sorted(range(len(sentences)), key=lambda i: -overlap[i])[:keep] if overlap[i] > 0]
    return " ".join(sentences[i] for i in sorted(best))


def extractive_fallback(contexts: Sequence[ContextItem], max_sources: int = 3, max_chars: int = 400,
                        query: str | None = None, sentences_per_source: int = 2) -> str:
    # Degraded answer when the LLM is unavailable: quote the best passages with citations.
    #
    # With the question given, each passage is cut to its most question-relevant sentences.
    if not contexts:
        return REFUSAL_TEXT
    lines = ["The language model is temporarily unavailable. The most relevant passages are:"]
    for ctx in contexts[:max_sources]:
        text = " ".join(ctx.text.split())
        if query:
            text = _relevant_sentences(text, query, sentences_per_source)
            if not text:  # nothing in this passage matches the question: do not quote it
                continue
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " …"
        lines.append(f"- {text} [{ctx.source_id}]")
    if len(lines) == 1:  # no passage shares a word with the question
        return REFUSAL_TEXT
    return "\n".join(lines)
