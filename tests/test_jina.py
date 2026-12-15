from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from app.retrieval import jina
from app.retrieval.jina import JinaAPIError, JinaEmbedder, JinaReranker
from tests.conftest import FakeEmbedder, FakeReranker


def fake_jina(calls: list, fail_first: int = 0, status: int = 429):
    # A stand-in for api.jina.ai: embeddings from FakeEmbedder (word overlap), scores from FakeReranker.
    emb, rer = FakeEmbedder(), FakeReranker()
    state = {"left": fail_first}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((request.url.path, body, request.headers.get("authorization")))
        if state["left"] > 0:
            state["left"] -= 1
            return httpx.Response(status, headers={"retry-after": "0"}, json={"detail": "slow down"})
        if request.url.path.endswith("/embeddings"):
            vecs = [emb._vec(t) * 3.0 for t in body["input"]]  # unnormalized on purpose
            data = [{"index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)][::-1]  # out of order on purpose
            return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 7}})
        scores = rer.score(body["query"], body["documents"])
        results = sorted(({"index": i, "relevance_score": s} for i, s in enumerate(scores)), key=lambda r: -r["relevance_score"])
        return httpx.Response(200, json={"results": results, "usage": {"total_tokens": 5}})

    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(jina.time, "sleep", lambda s: None)


def test_embedder_batches_keeps_order_normalizes_and_uses_tasks():
    calls = []
    emb = JinaEmbedder("k", dimension=256, batch_size=2, transport=fake_jina(calls))
    texts = ["variance is spread", "the mean", "standard deviation"]
    docs = emb.embed_documents(texts)
    query = emb.embed_query("what is variance")

    assert docs.shape == (3, 256) and np.allclose(np.linalg.norm(docs, axis=1), 1.0)
    assert np.allclose(docs[1], FakeEmbedder()._vec("the mean"))  # row order follows "index", not response order
    assert [len(c[1]["input"]) for c in calls] == [2, 1, 1]
    assert [c[1]["task"] for c in calls] == ["retrieval.passage", "retrieval.passage", "retrieval.query"]
    assert calls[0][2] == "Bearer k" and calls[0][1]["dimensions"] == 256
    assert query.shape == (256,) and emb.embed_documents([]).shape == (0, 256)


def test_reranker_maps_scores_back_to_input_order():
    calls = []
    scores = JinaReranker("k", transport=fake_jina(calls)).score("type ii error", ["a type ii error is", "unrelated", "error"])
    assert scores[0] > scores[2] > scores[1] == 0.0
    assert calls[0][1]["top_n"] == 3 and calls[0][1]["return_documents"] is False


def test_rate_limits_are_retried_and_bad_keys_explained():
    calls = []
    assert JinaReranker("k", transport=fake_jina(calls, fail_first=2)).score("q", ["q"]) == [1.0]
    assert len(calls) == 3

    with pytest.raises(JinaAPIError, match="JINA_API_KEY"):
        JinaReranker("bad", transport=fake_jina([], fail_first=9, status=401)).score("q", ["q"])


async def test_full_upload_and_question_in_jina_mode(settings, fake_llm, pdf_path):
    from app.container import Container
    from app.main import create_app
    from app.memory.store import InMemoryKeyValueStore

    calls = []
    transport = fake_jina(calls)
    container = await Container.create(
        settings, embedder=JinaEmbedder("k", dimension=256, transport=transport),
        reranker=JinaReranker("k", transport=transport), chat_provider=fake_llm, kv=InMemoryKeyValueStore(),
    )
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            with open(pdf_path, "rb") as handle:
                r = await http.post("/api/documents", files={"file": ("s.pdf", handle, "application/pdf")})
            assert r.status_code == 201, r.text
            answer = (await http.post("/api/query", json={"query": "What is a Type II error?", "conversation_id": "c"})).json()
    assert answer["status"] == "answered" and answer["citations"][0]["page"] == 2  # the hypothesis-testing page
    paths = {c[0] for c in calls}
    assert paths == {"/v1/embeddings", "/v1/rerank"}


def test_auto_provider_picks_jina_only_with_a_key():
    from pydantic import SecretStr

    from app.config import Settings

    assert Settings(_env_file=None).resolved_model_provider == "local"
    assert Settings(_env_file=None, jina_api_key=SecretStr("x")).resolved_model_provider == "jina"
    assert Settings(_env_file=None, jina_api_key=SecretStr("x"), model_provider="local").resolved_model_provider == "local"
