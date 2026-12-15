# Public multi-user mode: one private space per browser, read-only demo documents, daily limits, expiry.

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.infrastructure.rate_limiter import DailyQuota
from app.main import create_app, purge_expired_documents, seed_documents

ALICE = {"X-Session-ID": "a" * 32}
BOB = {"X-Session-ID": "b" * 32}


@pytest.fixture
async def public(container):
    container.settings.public_mode = True
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            yield http


async def upload(http, pdf_path, headers, name="statistics.pdf"):
    with open(pdf_path, "rb") as handle:
        return await http.post("/api/documents", files={"file": (name, handle, "application/pdf")}, headers=headers)


async def test_requests_without_a_session_id_are_rejected(public):
    assert (await public.get("/api/documents")).status_code == 401
    assert (await public.get("/api/documents", headers={"X-Session-ID": "short"})).status_code == 401
    assert (await public.get("/api/documents", headers=ALICE)).status_code == 200
    assert (await public.get("/api/health")).status_code == 200  # health stays open for the host's checks


async def test_visitors_never_see_each_others_documents(public, pdf_path):
    r = await upload(public, pdf_path, ALICE)
    assert r.status_code == 201, r.text
    doc_id = r.json()["document_id"]
    body = {"query": "What is a Type II error?", "conversation_id": "c1"}

    assert [d["document_id"] for d in (await public.get("/api/documents", headers=ALICE)).json()] == [doc_id]
    assert (await public.post("/api/query", json=body, headers=ALICE)).json()["status"] == "answered"

    assert (await public.get("/api/documents", headers=BOB)).json() == []
    assert (await public.post("/api/query", json=body, headers=BOB)).json()["citations"] == []
    assert (await public.post("/api/query", json={**body, "document_ids": [doc_id]}, headers=BOB)).status_code == 404
    assert (await public.delete(f"/api/documents/{doc_id}", headers=BOB)).status_code == 404
    assert (await public.delete(f"/api/documents/{doc_id}", headers=ALICE)).status_code == 204


async def test_demo_documents_are_readable_by_everyone_but_not_deletable(container, public, pdf_path):
    container.settings.seed_pdfs = [str(pdf_path)]
    [demo_id] = await seed_documents(container)

    listed = (await public.get("/api/documents", headers=BOB)).json()
    assert [(d["document_id"], d["shared"]) for d in listed] == [(demo_id, True)]
    answer = (await public.post("/api/query", json={"query": "What is a Type II error?", "conversation_id": "c"},
                                headers=BOB)).json()
    assert answer["status"] == "answered" and answer["citations"][0]["document_id"] == demo_id
    assert (await public.get(f"/api/documents/{demo_id}/pages/3/image", headers=BOB)).status_code in (200, 404)
    assert (await public.delete(f"/api/documents/{demo_id}", headers=BOB)).status_code == 403
    assert container.documents.has_document(demo_id)


async def test_daily_question_limit_and_limits_endpoint(container, public):
    container.settings.daily_queries_per_user = 2
    body = {"query": "variance?", "conversation_id": "c"}
    assert (await public.get("/api/limits", headers=ALICE)).json()["queries_left_today"] == 2
    for _ in range(2):
        assert (await public.post("/api/query", json=body, headers=ALICE)).status_code == 200
    blocked = await public.post("/api/query", json=body, headers=ALICE)
    assert blocked.status_code == 429 and "per day" in blocked.json()["detail"]
    assert (await public.get("/api/limits", headers=ALICE)).json()["queries_left_today"] == 0
    assert (await public.post("/api/query", json=body, headers=BOB)).status_code == 200  # Bob has his own count
    limits = (await public.get("/api/limits")).json()  # no session: still describes the deployment
    assert limits["public_mode"] is True and limits["queries_left_today"] is None


async def test_ip_limit_counts_every_session_from_one_address(container, public):
    container.settings.daily_queries_per_ip = 1
    container.settings.trust_proxy_headers = True
    body = {"query": "variance?", "conversation_id": "c"}
    same_ip = {"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}
    assert (await public.post("/api/query", json=body, headers={**ALICE, **same_ip})).status_code == 200
    assert (await public.post("/api/query", json=body, headers={**BOB, **same_ip})).status_code == 429
    other_ip = {"X-Forwarded-For": "198.51.100.2"}
    assert (await public.post("/api/query", json=body, headers={**BOB, **other_ip})).status_code == 200


async def test_document_limit_per_visitor(container, public, pdf_path, tmp_path):
    from tests.conftest import make_pdf

    container.settings.max_documents_per_user = 1
    assert (await upload(public, pdf_path, ALICE)).status_code == 201
    second = make_pdf(tmp_path / "other.pdf", pages=[[("body", "Entropy measures uncertainty in bits.")]])
    r = await upload(public, second, ALICE, "other.pdf")
    assert r.status_code == 403 and "delete one" in r.json()["detail"]
    assert (await upload(public, second, BOB, "other.pdf")).status_code == 201


async def test_old_visitor_documents_expire_but_demo_documents_stay(container, public, pdf_path):
    container.settings.seed_pdfs = [str(pdf_path)]
    [demo_id] = await seed_documents(container)
    visitor_id = (await upload(public, pdf_path, ALICE)).json()["document_id"]

    container.settings.visitor_document_ttl_hours = 24
    assert await purge_expired_documents(container) == []  # just uploaded
    later = datetime.now(timezone.utc) + timedelta(hours=25)
    assert await purge_expired_documents(container, now=later) == [visitor_id]
    assert container.documents.has_document(demo_id) and not container.documents.has_document(visitor_id)


async def test_api_keys_still_work_in_public_mode(container, public):
    from pydantic import SecretStr

    container.settings.api_keys = [SecretStr("team-key")]
    assert (await public.get("/api/documents", headers={"X-API-Key": "team-key"})).status_code == 200
    assert (await public.get("/api/documents", headers={"X-API-Key": "wrong", **ALICE})).status_code == 401
    assert (await public.get("/api/documents", headers=ALICE)).status_code == 200


def test_daily_quota_resets_each_day():
    day = ["2026-12-14"]
    quota = DailyQuota(day=lambda: day[0])
    assert quota.take("k", 2) and quota.take("k", 2) and not quota.take("k", 2)
    assert quota.used("k") == 2
    day[0] = "2026-12-15"
    assert quota.used("k") == 0 and quota.take("k", 2)
    assert all(quota.take("u", 0) for _ in range(5))  # 0 = unlimited
