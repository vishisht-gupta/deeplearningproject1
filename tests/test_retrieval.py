from __future__ import annotations

import pytest

from app.ingestion.metadata import Chunk, DocumentRecord
from app.retrieval.bm25_retriever import BM25Retriever, tokenize
from app.retrieval.fusion import append_fusion, reciprocal_rank_fusion
from app.retrieval.query_router import QueryRouter, QueryType, extract_comparison_entities, keyword_rewrite
from app.retrieval.vector_store import LocalVectorStore
from app.storage.document_store import DocumentStore
from tests.conftest import FakeEmbedder, make_pdf


def _doc(store: DocumentStore, doc_id: str, texts: list[str]) -> list[Chunk]:
    chunks = [
        Chunk(chunk_id=f"{doc_id}-p1-c{i}", document_id=doc_id, document_name=f"{doc_id}.pdf", page=1,
              chunk_index=i, text=t)
        for i, t in enumerate(texts)
    ]
    store.add_document(
        DocumentRecord(document_id=doc_id, document_name=f"{doc_id}.pdf", sha256=doc_id, page_count=1,
                       chunk_count=len(chunks), strategy="structure", embedding_model="m"),
        chunks,
    )
    return chunks


# RRF
def test_rrf_matches_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement_and_weights():
    ranked = [item for item, _ in reciprocal_rank_fusion([["x", "shared"], ["y", "shared"]])]
    assert ranked[0] == "shared"
    weighted = reciprocal_rank_fusion([["dense"], ["bm25"]], weights=[1.0, 2.0])
    assert weighted[0][0] == "bm25"
    assert [i for i, _ in append_fusion([["a", "b"], ["b", "c"]])] == ["a", "b", "c"]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1, 2])


# BM25 (fixes the v1 overwrite bug)
def test_bm25_keeps_all_documents_and_supports_delete_and_filters(tmp_path):
    store = DocumentStore(tmp_path)
    bm25 = BM25Retriever(store)
    _doc(store, "a" * 16, ["variance measures spread around the mean", "unrelated cooking text"])
    _doc(store, "b" * 16, ["regression coefficients and residual analysis", "more cooking"])

    assert bm25.search("variance", 5)[0].chunk.document_id == "a" * 16  # first doc still indexed
    assert bm25.search("residual", 5)[0].chunk.document_id == "b" * 16
    assert bm25.search("variance", 5, document_ids=["b" * 16]) == []

    restarted = BM25Retriever(DocumentStore(tmp_path))  # survives a restart
    assert restarted.search("variance", 5)

    store.remove_document("a" * 16)
    assert bm25.search("variance", 5) == []


def test_tokenizer_drops_stopwords():
    assert tokenize("What is the p-value of a test?") == ["p", "value", "test"]


# vector store
def test_local_vector_store_filter_delete_and_persistence(tmp_path):
    emb = FakeEmbedder()
    chunks = [
        Chunk(chunk_id=f"c{i}", document_id=d, document_name="x", page=1, chunk_index=i, text=t)
        for i, (d, t) in enumerate([("d1", "variance spread"), ("d2", "variance again"), ("d2", "cooking")])
    ]
    store = LocalVectorStore(tmp_path / "v")
    store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))
    assert store.query(emb.embed_query("variance"), 1)[0][0] in {"c0", "c1"}
    assert [cid for cid, _ in store.query(emb.embed_query("variance"), 5, ["d2"])] [0] == "c1"
    store.delete(["c1"])
    reloaded = LocalVectorStore(tmp_path / "v")
    assert {cid for cid, _ in reloaded.query(emb.embed_query("variance"), 5)} == {"c0", "c2"}


# query router
@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is CNN?", QueryType.SIMPLE),
        ("Compare CNN and ViT", QueryType.COMPARISON),
        ("What is the difference between Type I and Type II errors?", QueryType.COMPARISON),
        ("Explain equation 4", QueryType.TECHNICAL),
        ("Summarize the entire document", QueryType.SUMMARY),
        ("What is the capital of France?", QueryType.SIMPLE),
    ],
)
def test_router_classification(query, expected):
    assert QueryRouter().plan(query).query_type == expected


def test_comparison_entities_share_head_noun():
    assert extract_comparison_entities("What is the difference between Type I and Type II errors?") == [
        "Type I errors",
        "Type II errors",
    ]
    assert extract_comparison_entities("Compare CNN and ViT") == ["CNN", "ViT"]


def test_technical_queries_boost_bm25_and_follow_ups_use_history():
    router = QueryRouter()
    assert router.plan("Explain equation 4").bm25_weight > 1
    plan = router.plan("what about its variance?", history=[{"query": "What is a normal distribution?"}])
    assert plan.is_follow_up and "normal distribution" in plan.retrieval_queries[0]
    assert not router.plan("what about its variance?").is_follow_up


def test_keyword_rewrite():
    assert keyword_rewrite("Can you please explain what the p-value means?") == "p value"


# full hybrid retrieval
async def test_hybrid_retrieval_end_to_end(container, tmp_path):
    await container.ingestion.ingest(make_pdf(tmp_path / "s.pdf"), "s.pdf", analyze_images=False)
    plan = container.router.plan("What is a Type II error?")
    result = container.retriever.retrieve(plan)
    assert result.contexts and result.contexts[0].source_id == "S1"
    assert "Type II error" in result.contexts[0].text
    assert result.top_score is not None and result.top_score >= 0.5
    assert set(result.timings_ms) == {"search", "fusion", "rerank"}

    comparison = container.retriever.retrieve(container.router.plan("Compare variance and the Central Limit Theorem"))
    texts = " ".join(c.text for c in comparison.contexts)
    assert "Variance is" in texts and "Central Limit Theorem" in texts

    summary = container.retriever.retrieve(container.router.plan("Summarize the document"))
    pages = [c.chunk.page for c in summary.contexts]
    assert pages == sorted(pages) and len(set(pages)) >= 2


async def test_reranker_failure_degrades_gracefully(container, tmp_path):
    await container.ingestion.ingest(make_pdf(tmp_path / "s.pdf"), "s.pdf", analyze_images=False)

    class Broken:
        def score(self, q, texts):
            raise RuntimeError("model crashed")

    container.retriever.reranker = Broken()
    result = container.retriever.retrieve(container.router.plan("variance"))
    assert result.rerank_failed and result.contexts and result.top_score is None
