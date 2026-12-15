from __future__ import annotations

import json

import httpx
import pytest

from app.main import create_app


@pytest.fixture
async def client(container):
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            yield http


async def upload(client, pdf_path, **params):
    with open(pdf_path, "rb") as handle:
        return await client.post(
            "/api/documents", params=params, files={"file": ("statistics.pdf", handle, "application/pdf")}
        )


async def test_upload_list_query_delete_flow(client, pdf_path):
    response = await upload(client, pdf_path)
    assert response.status_code == 201, response.text
    body = response.json()
    doc_id = body["document_id"]
    assert body["total_pages"] == 3 and body["image_chunks"] == 1 and body["results"] == body["visual_pages"]

    image = await client.get(f"/api/documents/{doc_id}/pages/3/image")
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"

    docs = (await client.get("/api/documents")).json()
    assert [d["document_id"] for d in docs] == [doc_id]

    answer = await client.post("/api/query", json={"query": "What is a Type II error?", "conversation_id": "u_1"})
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert data["status"] == "answered" and data["citations"][0]["document_id"] == doc_id
    assert data["sources"][0]["page"] == data["citations"][0]["page"]  # legacy field
    assert answer.headers["x-request-id"]

    cached = (await client.post("/api/query", json={"query": "what is a type II error", "conversation_id": "u_1"})).json()
    assert cached["cached"] is True

    assert (await client.delete(f"/api/documents/{doc_id}")).status_code == 204
    assert (await client.get("/api/documents")).json() == []
    after = (await client.post("/api/query", json={"query": "What is a Type II error?", "conversation_id": "u_1"})).json()
    assert after["status"] == "no_answer" and after["cached"] is False  # cache invalidated by corpus change


async def test_legacy_analyze_pdf_endpoint(client, pdf_path):
    with open(pdf_path, "rb") as handle:
        response = await client.post("/api/analyze-pdf", files={"file": ("s.pdf", handle, "application/pdf")})
    body = response.json()
    assert response.status_code == 200 and body["total_pages"] == 3 and body["results"][0]["page"] == 3


async def test_streaming_endpoint(client, pdf_path):
    await upload(client, pdf_path, analyze_images="false")
    response = await client.post("/api/query/stream", json={"query": "What is variance?", "conversation_id": "s1"})
    events = [block for block in response.text.split("\n\n") if block.strip()]
    names = [e.split("\n")[0].removeprefix("event: ") for e in events]
    assert names[0] == "meta" and names[-1] == "done" and "token" in names
    done = json.loads(events[-1].split("data: ", 1)[1])
    assert done["status"] == "answered" and done["citations"]


async def test_validation_errors(client, tmp_path):
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"not a pdf")
    with open(bad, "rb") as handle:
        r = await client.post("/api/documents", files={"file": ("x.pdf", handle, "application/pdf")})
    assert r.status_code == 415
    r = await client.post("/api/query", json={"query": "hi", "conversation_id": "../etc"})
    assert r.status_code == 422
    r = await client.post("/api/query", json={"query": "hi", "conversation_id": "ok", "document_ids": ["ffffffffffffffff"]})
    assert r.status_code == 404
    assert (await client.delete("/api/documents/not-an-id")).status_code == 422


async def test_source_files_are_not_served(client):
    # v1 served the project directory (incl. API keys) as static files.
    assert (await client.get("/app/config.py")).status_code == 404
    assert (await client.get("/.env")).status_code == 404
    assert (await client.get("/")).status_code == 200


async def test_health_ready_metrics(client):
    assert (await client.get("/api/health")).json() == {"status": "ok"}
    ready = await client.get("/api/ready")
    assert ready.json()["checks"]["kv_store"]["backend"] == "memory"
    metrics = (await client.get("/api/metrics")).json()
    assert "counters" in metrics and "llm" in metrics


async def test_api_key_and_rate_limit(container, pdf_path):
    from pydantic import SecretStr

    container.settings.api_keys = [SecretStr("secret-key")]
    from app.infrastructure.rate_limiter import KeyedRateLimiter

    container.api_limiter = KeyedRateLimiter(rate_per_minute=60, burst=1)
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            body = {"query": "variance?", "conversation_id": "x"}
            assert (await http.post("/api/query", json=body)).status_code == 401
            ok = await http.post("/api/query", json=body, headers={"X-API-Key": "secret-key"})
            assert ok.status_code == 200
            limited = await http.post("/api/query", json=body, headers={"X-API-Key": "secret-key"})
            assert limited.status_code == 429


async def test_documents_are_isolated_between_api_keys(container, pdf_path):
    # Each API key (tenant) sees, queries, deletes and fetches images of only its own documents.
    from pydantic import SecretStr

    container.settings.api_keys = [SecretStr("key-alice"), SecretStr("key-bob")]
    alice, bob = {"X-API-Key": "key-alice"}, {"X-API-Key": "key-bob"}
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            with open(pdf_path, "rb") as handle:
                files = {"file": ("statistics.pdf", handle, "application/pdf")}
                r = await http.post("/api/documents", files=files, headers=alice)
            assert r.status_code == 201, r.text
            doc_id = r.json()["document_id"]

            # Alice sees and can query her document
            assert [d["document_id"] for d in (await http.get("/api/documents", headers=alice)).json()] == [doc_id]
            body = {"query": "What is a Type II error?", "conversation_id": "c1"}
            mine = (await http.post("/api/query", json=body, headers=alice)).json()
            assert mine["status"] == "answered" and mine["citations"][0]["document_id"] == doc_id

            # Bob sees nothing, retrieves nothing, and gets 404s for Alice's id
            assert (await http.get("/api/documents", headers=bob)).json() == []
            theirs = (await http.post("/api/query", json=body, headers=bob)).json()
            assert theirs["status"] == "no_answer" and theirs["citations"] == []
            scoped = {**body, "document_ids": [doc_id]}
            assert (await http.post("/api/query", json=scoped, headers=bob)).status_code == 404
            assert (await http.get(f"/api/documents/{doc_id}/pages/3/image", headers=bob)).status_code == 404
            assert (await http.delete(f"/api/documents/{doc_id}", headers=bob)).status_code == 404

            # ... so Alice's document survives Bob's delete attempt
            assert (await http.get(f"/api/documents/{doc_id}/pages/3/image", headers=alice)).status_code == 200
            assert len((await http.get("/api/documents", headers=alice)).json()) == 1


async def test_same_file_uploaded_by_two_tenants_stays_separate(container, pdf_path):
    from pydantic import SecretStr

    container.settings.api_keys = [SecretStr("key-alice"), SecretStr("key-bob")]
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            ids = {}
            for who in ("alice", "bob"):
                with open(pdf_path, "rb") as handle:
                    r = await http.post(
                        "/api/documents",
                        files={"file": ("s.pdf", handle, "application/pdf")},
                        headers={"X-API-Key": f"key-{who}"},
                    )
                assert r.status_code == 201 and r.json()["already_ingested"] is False
                ids[who] = r.json()["document_id"]
            assert ids["alice"] != ids["bob"]
            assert (await http.delete(f"/api/documents/{ids['bob']}", headers={"X-API-Key": "key-bob"})).status_code == 204
            left = (await http.get("/api/documents", headers={"X-API-Key": "key-alice"})).json()
            assert [d["document_id"] for d in left] == [ids["alice"]]


async def test_upload_rejects_password_protected_and_oversized_pdfs(container, pdf_path, tmp_path):
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz

    locked = tmp_path / "locked.pdf"
    with fitz.open(pdf_path) as doc:
        doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    truncated = tmp_path / "truncated.pdf"
    truncated.write_bytes(pdf_path.read_bytes()[:300])
    container.settings.max_pdf_pages = 2  # the fixture PDF has 3 pages

    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            for path, expected in [(locked, "password-protected"), (truncated, "not a readable PDF"),
                                   (pdf_path, "the limit is 2")]:
                with open(path, "rb") as handle:
                    r = await http.post("/api/documents", files={"file": (path.name, handle, "application/pdf")})
                assert r.status_code == 422 and expected in r.json()["detail"], (path.name, r.text)
            assert (await http.get("/api/documents")).json() == []


async def test_background_upload_returns_202_and_job_reports_result(container, pdf_path, tmp_path):
    from pydantic import SecretStr

    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz

    locked = tmp_path / "locked.pdf"
    with fitz.open(pdf_path) as doc:
        doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    container.settings.api_keys = [SecretStr("key-alice"), SecretStr("key-bob")]
    alice, bob = {"X-API-Key": "key-alice"}, {"X-API-Key": "key-bob"}
    app = create_app(container=container)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
            jobs = {}
            for path in (pdf_path, locked):
                with open(path, "rb") as handle:
                    r = await http.post("/api/documents?background=true", headers=alice,
                                        files={"file": (path.name, handle, "application/pdf")})
                assert r.status_code == 202 and r.json()["status"] == "queued", r.text
                jobs[path.name] = r.json()["job_id"]
            await container.jobs.join()

            good = (await http.get(f"/api/jobs/{jobs['statistics.pdf']}", headers=alice)).json()
            assert good["status"] == "done" and good["result"]["total_pages"] == 3
            bad = (await http.get(f"/api/jobs/{jobs['locked.pdf']}", headers=alice)).json()
            assert bad["status"] == "failed" and "password-protected" in bad["error"]
            assert (await http.get(f"/api/jobs/{jobs['statistics.pdf']}", headers=bob)).status_code == 404
            listed = (await http.get("/api/documents", headers=alice)).json()
            assert [d["document_id"] for d in listed] == [good["result"]["document_id"]]


async def test_seed_pdfs_are_ingested_once_at_startup(container, pdf_path, tmp_path):
    from app.main import seed_documents

    container.settings.seed_pdfs = [str(pdf_path), str(tmp_path / "missing.pdf")]
    assert len(await seed_documents(container)) == 1  # the missing path is skipped with a warning
    assert await seed_documents(container) == []  # already there after a restart with persistent data
    assert len(container.documents.list_documents()) == 1


def test_seed_pdfs_setting_parses_a_comma_separated_env_value(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("SEED_PDFS", "a.pdf, docs/b.pdf")
    assert Settings(_env_file=None).seed_pdfs == ["a.pdf", "docs/b.pdf"]
