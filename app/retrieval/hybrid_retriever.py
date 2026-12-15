# Hybrid retrieval pipeline.
#
# query plan -+- dense  (top 20 per retrieval query)
#             +- BM25   (top 20 per retrieval query)
#             +- overview (summary queries only)
#                    |
#                  RRF  (weighted by query type)  → top 15 candidates
#                    |
#              cross-encoder rerank  → top 5 (8 for summaries)
#                    |
#       context assembly (parent expansion, char budget, [S1..Sn])

from __future__ import annotations

import logging
import time
from typing import Sequence

from app.config import Settings
from app.ingestion.metadata import Chunk
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.fusion import append_fusion, reciprocal_rank_fusion
from app.retrieval.query_router import QueryPlan, QueryType
from app.retrieval.reranker import Reranker
from app.retrieval.types import ContextItem, RetrievalResult, ScoredChunk
from app.storage.document_store import DocumentStore

logger = logging.getLogger(__name__)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        reranker: Reranker | None,
        documents: DocumentStore,
        settings: Settings,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker
        self.documents = documents
        self.s = settings

    # stages
    def _overview(self, document_ids: Sequence[str] | None, limit: int = 12) -> list[Chunk]:
        # Section representatives spread over the document (hierarchical retrieval).
        chunks = [c for c in self.documents.all_chunks(document_ids) if c.modality == "text"]
        if not chunks:
            return []
        firsts: list[Chunk] = []
        seen: set[tuple[str, str | None]] = set()
        for chunk in chunks:
            key = (chunk.document_id, chunk.section)
            if key not in seen:
                seen.add(key)
                firsts.append(chunk)
        pool = firsts if len(firsts) >= 3 else chunks
        if len(pool) <= limit:
            return pool
        step = len(pool) / limit
        return [pool[int(i * step)] for i in range(limit)]

    def _candidate_lists(self, plan: QueryPlan, document_ids) -> tuple[list[list[str]], list[float], dict[str, ScoredChunk]]:
        lists: list[list[str]] = []
        weights: list[float] = []
        pool: dict[str, ScoredChunk] = {}

        def add(results: list[ScoredChunk], weight: float) -> None:
            ids = []
            for item in results:
                cid = item.chunk.chunk_id
                ids.append(cid)
                if cid in pool:
                    pool[cid].sources = tuple(sorted(set(pool[cid].sources) | set(item.sources)))
                else:
                    pool[cid] = ScoredChunk(chunk=item.chunk, sources=item.sources)
            if ids:
                lists.append(ids)
                weights.append(weight)

        for query in plan.retrieval_queries:
            if self.s.retrieval_mode in ("hybrid", "dense"):
                add(self.dense.search(query, self.s.dense_top_k, document_ids), plan.dense_weight)
            if self.s.retrieval_mode in ("hybrid", "bm25"):
                add(self.bm25.search(query, self.s.bm25_top_k, document_ids), plan.bm25_weight)
        if plan.hierarchical:
            add([ScoredChunk(chunk=c, sources=("overview",)) for c in self._overview(document_ids)], 1.0)
        return lists, weights, pool

    def _rerank(self, plan: QueryPlan, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        texts = [c.chunk.embedding_text() for c in candidates]
        per_query = [self.reranker.score(q, texts) for q in plan.rerank_queries]
        for i, cand in enumerate(candidates):
            cand.score = max(scores[i] for scores in per_query)
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)

        if plan.query_type in (QueryType.COMPARISON, QueryType.MULTI_PART) and len(per_query) > 1:
            # guarantee each compared entity / each part of the question gets its best supporting chunk
            chosen: list[ScoredChunk] = []
            for scores in per_query[1:]:
                best = max(range(len(candidates)), key=lambda i: scores[i])
                if scores[best] >= self.s.retrieval_min_score and candidates[best] not in chosen:
                    chosen.append(candidates[best])
            # and, across several documents, each relevant document gets its best chunk ("compare report A and B")
            documents = dict.fromkeys(c.chunk.document_id for c in ranked)
            if len(documents) > 1:
                for doc in documents:
                    best = next((c for c in ranked if c.chunk.document_id == doc), None)
                    if best is not None and best.score >= self.s.retrieval_min_score and best not in chosen:
                        chosen.append(best)
            ranked = chosen + [c for c in ranked if c not in chosen]
        return ranked

    def _assemble(self, ranked: list[ScoredChunk], plan: QueryPlan) -> list[ContextItem]:
        limit = self.s.summary_top_k if plan.hierarchical else self.s.final_top_k
        contexts: list[ContextItem] = []
        used_parents: set[str] = set()
        budget = self.s.max_context_chars
        for item in ranked:
            if len(contexts) >= limit:
                break
            chunk = item.chunk
            text = chunk.text
            if chunk.parent_chunk_id:
                if chunk.parent_chunk_id in used_parents:
                    continue
                parent = self.documents.get_parent(chunk.parent_chunk_id)
                if parent:
                    used_parents.add(chunk.parent_chunk_id)
                    text = parent.text
            if contexts and len(text) > budget:
                break
            budget -= len(text)
            contexts.append(ContextItem(source_id=f"S{len(contexts) + 1}", chunk=chunk, text=text, score=item.score))
        if plan.hierarchical:  # summaries read better in document order
            contexts.sort(key=lambda c: (c.chunk.document_id, c.chunk.chunk_index))
            for i, ctx in enumerate(contexts, start=1):
                ctx.source_id = f"S{i}"
        return contexts

    # public
    def retrieve(self, plan: QueryPlan, document_ids: Sequence[str] | None = None) -> RetrievalResult:
        result = RetrievalResult()
        start = time.perf_counter()
        lists, weights, pool = self._candidate_lists(plan, document_ids)
        result.timings_ms["search"] = _ms(start)

        start = time.perf_counter()
        fused = (
            reciprocal_rank_fusion(lists, k=self.s.rrf_k, weights=weights)
            if self.s.fusion_mode == "rrf"
            else append_fusion(lists)
        )
        candidates = [pool[cid] for cid, _ in fused[: self.s.rerank_candidates]]
        result.candidates = candidates
        result.timings_ms["fusion"] = _ms(start)
        if not candidates:
            return result

        start = time.perf_counter()
        ranked = candidates
        if self.s.rerank_enabled and self.reranker is not None:
            try:
                ranked = self._rerank(plan, [ScoredChunk(c.chunk, None, c.sources) for c in candidates])
                result.top_score = max((c.score for c in ranked), default=None)
            except Exception as exc:  # degrade to fusion order instead of failing the request
                logger.warning("reranker failed, falling back to fusion order: %s", exc)
                result.rerank_failed = True
        result.timings_ms["rerank"] = _ms(start)
        result.reranked = ranked
        result.contexts = self._assemble(ranked, plan)
        return result
