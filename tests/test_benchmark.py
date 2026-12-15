# Load-test ramp logic, run against the real app with fake models.

from __future__ import annotations

import httpx

from app.main import create_app
from scripts import benchmark
from tests.conftest import AuthError


async def _client_with_document(container, pdf_path):
    await container.ingestion.ingest(pdf_path, pdf_path.name)
    app = create_app(container=container)
    return app, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_ramp_finds_the_breaking_level(container, pdf_path):
    app, client = await _client_with_document(container, pdf_path)
    async with app.router.lifespan_context(app), client:
        report = await benchmark.ramp(client, "/api", ["What is a Type II error?"], [1, 2, 4], requests=4, unique=True,
                                      api_key=None, slo_p95_ms=1e9, max_error_rate=0.01)
        assert [lv["concurrency"] for lv in report["levels"]] == [1, 2, 4] and report["breaking_concurrency"] is None
        assert report["max_ok_concurrency"] == 4 and report["levels"][0]["success_rate"] == 1.0

        tight = await benchmark.ramp(client, "/api", ["What is a Type II error?"], [1, 2], requests=2, unique=True,
                                     api_key=None, slo_p95_ms=0.001, max_error_rate=0.01)
        assert tight["breaking_concurrency"] == 1 and len(tight["levels"]) == 1  # stops at the first break
        assert "SLO" in tight["levels"][0]["breaks"]


async def test_degraded_answers_count_as_failures(container, pdf_path, fake_llm):
    app, client = await _client_with_document(container, pdf_path)
    fake_llm.script = [AuthError()] * 10  # provider down: answers degrade to passages
    async with app.router.lifespan_context(app), client:
        level = await benchmark.run_level(client, "/api", ["What is a Type II error?"], 2, 2, True, None)
    assert level["http"] == {"200": 2} and level["success_rate"] == 0.0
    assert benchmark.breaks(level, None, 0.01).startswith("error rate")
