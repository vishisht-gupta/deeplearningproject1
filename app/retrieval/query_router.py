# Rule-based query classification and retrieval planning (no LLM call).
#
# | type        | example                          | strategy                                   |
# |-------------|----------------------------------|--------------------------------------------|
# | simple      | "What is CNN?"                   | standard hybrid retrieval                   |
# | comparison  | "Compare CNN and ViT"            | multi-query: one sub-query per entity       |
# | technical   | "Explain equation 4"             | keyword-weighted fusion (BM25 x2)           |
# | summary     | "Summarize the document"         | hierarchical: section representatives       |
# | multi_part  | "What is X? How is Y computed?"  | one sub-query per part, each part covered   |
#
# Multi-part questions are split by rules (several question marks, "(a) … (b) …",
# "…, and how/why/which …"); an optional LLM step (ENABLE_LLM_DECOMPOSITION) can
# split complex questions the rules miss.
#
# Out-of-scope questions ("capital of France?") are not detected by rules:
# they are refused after retrieval when no chunk clears the rerank threshold,
# which avoids an extra LLM call and works for any document collection.

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class QueryType(str, Enum):
    SIMPLE = "simple"
    COMPARISON = "comparison"
    TECHNICAL = "technical"
    SUMMARY = "summary"
    MULTI_PART = "multi_part"


@dataclass
class QueryPlan:
    query: str  # what the user asked
    query_type: QueryType
    retrieval_queries: list[str]  # queries sent to the retrievers
    rerank_queries: list[str]  # queries the cross-encoder scores against
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    hierarchical: bool = False
    is_follow_up: bool = False
    sub_queries: list[str] = field(default_factory=list)


_SUMMARY = re.compile(
    r"\b(summar(y|ise|ize|izing|ising)|overview|tl;?dr|main (points|ideas|contributions?)|"
    r"key (points|takeaways|findings)|(whole|entire|full) (document|paper|pdf|file)|what is this (document|paper|pdf) about)\b",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"\b(compare|comparing|comparison|contrast|versus|vs\.?|differences? between|similarit(y|ies) between|better than)\b",
    re.IGNORECASE,
)
_TECHNICAL = re.compile(
    r"\b(equation|eqn?\.?|formula|derivation|derive|theorem|lemma|proof|table|figure|fig\.?|"
    r"algorithm|section\s+\d|appendix|notation)\b|[=∑∫√≤≥±^]|\b(eq|fig|table)\s*\(?\d",
    re.IGNORECASE,
)
_FOLLOW_UP_START = re.compile(r"^(and|also|so|then|what about|how about|why|what else|more on)\b", re.IGNORECASE)
_PRONOUN = re.compile(r"\b(it|its|this|that|these|those|they|them|their|the former|the latter|above)\b", re.IGNORECASE)
_SPLIT_ENTITIES = re.compile(r"\s+(?:and|vs\.?|versus|with|to|from)\s+|\s*,\s*", re.IGNORECASE)
_COMPARISON_LEAD = re.compile(
    r"(?:differences? between|similarit(?:y|ies) between|compare|comparing|contrast|comparison of|comparison between)\s+(.+)",
    re.IGNORECASE,
)
_TRAILING = re.compile(r"\s+(in terms of|with respect to|regarding|for)\b.*$", re.IGNORECASE)
_ENUMERATED = re.compile(r"(?:^|\s)(?:\(?[a-e]\)|\(?[1-5]\)|\(?(?:i|ii|iii|iv)\))\s+", re.IGNORECASE)
_CLAUSE_JOIN = re.compile(
    r"(?:,\s*|;\s*|\s+)(?:and\s+(?:also\s+)?|also\s+|then\s+)"
    r"(?=(?:what|how|why|when|which|who|where|list|explain|describe|give|state|show|name|is|are|does|do|can)\b)",
    re.IGNORECASE,
)
_QUESTION_WORD = re.compile(r"^(what|how|why|when|which|who|where|list|explain|describe|give|state|show|name|is|are|"
                            r"does|do|can|define|find|compute|calculate)\b", re.IGNORECASE)


def _strip(text: str) -> str:
    return text.strip().strip("?.!").strip()


def extract_comparison_entities(query: str) -> list[str]:
    match = _COMPARISON_LEAD.search(query)
    target = match.group(1) if match else query
    target = _TRAILING.sub("", _strip(target))
    parts = [_strip(p) for p in _SPLIT_ENTITIES.split(target) if p and len(_strip(p)) > 1]
    parts = [re.sub(r"^(the|a|an)\s+", "", p, flags=re.IGNORECASE) for p in parts]
    if len(parts) < 2:
        return []
    # "Type I and Type II errors" -> share the head noun with the shorter entities
    head = parts[-1].split()[-1]
    if len(parts[-1].split()) > 1:
        parts = [p if len(p.split()) >= len(parts[-1].split()) or p.endswith(head) else f"{p} {head}" for p in parts]
    return parts[:4]


def split_multi_part(query: str, max_parts: int = 4) -> list[str]:
    # Split a question that asks several things into its parts; [] when it asks one thing.
    def keep(parts: list[str]) -> list[str]:
        parts = [_strip(p) for p in parts]
        parts = [p for p in parts if len(p.split()) >= 3]
        return parts[:max_parts] if len(parts) >= 2 else []

    if query.count("?") >= 2:  # "What is X? How is Y computed?"
        parts = _resolve_it(keep([p for p in query.split("?") if p.strip()]))
        if parts:
            return parts
    if len(_ENUMERATED.findall(query)) >= 2:  # "(a) define X (b) compute Y"
        pieces = _ENUMERATED.split(query)
        lead = _strip(pieces[0])
        parts = keep(pieces[1:])
        if parts:  # a shared lead-in ("For the grammar below:") belongs to every part
            return [f"{lead} {p}" if lead and len(lead.split()) <= 12 else p for p in parts]
    pieces = _CLAUSE_JOIN.split(query)
    if len(pieces) >= 2 and _QUESTION_WORD.match(pieces[0].strip()):
        return _resolve_it(keep(pieces))
    return []


_SUBJECT = re.compile(r"^(?:what|who)\s+(?:is|are|was|were)\s+(?:an?\s+|the\s+)?(.+)$", re.IGNORECASE)


def _resolve_it(parts: list[str]) -> list[str]:
    # 'What is a DAG' + 'how is it built' -> 'how is a DAG built': each part must stand alone for retrieval.
    if not parts:
        return parts
    match = _SUBJECT.match(parts[0])
    if not match:
        return parts
    subject = match.group(1)
    return [parts[0], *[re.sub(r"\b(it|they)\b", subject, p, flags=re.IGNORECASE) for p in parts[1:]]]


class QueryRouter:
    def plan(self, query: str, history: list[dict] | None = None) -> QueryPlan:
        query = query.strip()
        history = history or []
        words = query.split()

        is_follow_up = bool(history) and len(words) <= 12 and bool(
            _FOLLOW_UP_START.search(query) or _PRONOUN.search(query)
        )
        retrieval_query = query
        if is_follow_up:
            # Resolve references cheaply: retrieve with the previous question as context.
            retrieval_query = f"{history[-1].get('query', '')} {query}".strip()

        if _SUMMARY.search(query):
            return QueryPlan(
                query=query,
                query_type=QueryType.SUMMARY,
                retrieval_queries=[retrieval_query],
                rerank_queries=[retrieval_query],
                hierarchical=True,
                is_follow_up=is_follow_up,
            )
        if _COMPARISON.search(query):
            entities = extract_comparison_entities(query)
            if entities:
                return QueryPlan(
                    query=query,
                    query_type=QueryType.COMPARISON,
                    retrieval_queries=[retrieval_query, *entities],
                    rerank_queries=[retrieval_query, *entities],
                    is_follow_up=is_follow_up,
                    sub_queries=entities,
                )
        parts = split_multi_part(query)
        if parts:
            technical = bool(_TECHNICAL.search(query))
            return QueryPlan(
                query=query,
                query_type=QueryType.MULTI_PART,
                retrieval_queries=[retrieval_query, *parts],
                rerank_queries=[retrieval_query, *parts],
                bm25_weight=2.0 if technical else 1.0,
                is_follow_up=is_follow_up,
                sub_queries=parts,
            )
        if _TECHNICAL.search(query):
            return QueryPlan(
                query=query,
                query_type=QueryType.TECHNICAL,
                retrieval_queries=[retrieval_query],
                rerank_queries=[retrieval_query],
                dense_weight=1.0,
                bm25_weight=2.0,
                is_follow_up=is_follow_up,
            )
        return QueryPlan(
            query=query,
            query_type=QueryType.SIMPLE,
            retrieval_queries=[retrieval_query],
            rerank_queries=[retrieval_query],
            is_follow_up=is_follow_up,
        )


def keyword_rewrite(query: str) -> str:
    # Deterministic fallback rewrite: drop question scaffolding, keep content words.
    from app.retrieval.bm25_retriever import tokenize

    scaffolding = {"explain", "describe", "tell", "define", "definition", "mean", "means", "meaning", "please", "give"}
    tokens = [t for t in tokenize(query) if t not in scaffolding]
    return " ".join(tokens) or query


def plan_from_parts(plan: QueryPlan, parts: list[str]) -> QueryPlan:
    # Turn a plan into a multi-part plan from sub-questions found elsewhere (e.g. by the LLM decomposition step).
    parts = [p.strip() for p in parts if p and p.strip()][:4]
    if len(parts) < 2:
        return plan
    base = plan.retrieval_queries[0]
    return QueryPlan(query=plan.query, query_type=QueryType.MULTI_PART, retrieval_queries=[base, *parts],
                     rerank_queries=[base, *parts], dense_weight=plan.dense_weight, bm25_weight=plan.bm25_weight,
                     is_follow_up=plan.is_follow_up, sub_queries=parts)
