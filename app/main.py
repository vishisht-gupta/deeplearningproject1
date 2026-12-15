# FastAPI application.
#
# Run locally:   uvicorn app.main:app --reload --port 8005
# Then open:     http://127.0.0.1:8005
#
# Security fix vs v1: v1 mounted ``StaticFiles(directory=".")`` at "/", which
# served the project's own source files – including the hard-coded API keys –
# to anyone who requested e.g. ``/llm_client.py``. Only ``static/`` is served now.

from __future__ import annotations

import asyncio
import contextlib
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import documents, health, query
from app.config import SHARED_OWNER, Settings, get_settings
from app.container import Container
from app.observability.logger import get_logger, request_id_var, setup_logging
from app.observability.metrics import metrics

log = get_logger(__name__)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


async def seed_documents(container: Container) -> list[str]:
    # Ingest SEED_PDFS that are not in the store yet (idempotent: same file, same id).
    seeded = []
    for raw in container.settings.seed_pdfs:
        path = Path(raw)
        if not path.is_file():
            log.warning("seed_pdf_missing", extra={"fields": {"path": raw}})
            continue
        try:
            report = await container.ingestion.ingest(path, path.name, analyze_images=False)
        except Exception as exc:  # a bad seed file must not stop the API from starting
            log.error("seed_pdf_failed", extra={"fields": {"path": raw, "error": type(exc).__name__}})
            continue
        if not report.already_ingested:
            seeded.append(report.document_id)
    return seeded


async def purge_expired_documents(container: Container, now: datetime | None = None) -> list[str]:
    # Delete visitors' documents older than VISITOR_DOCUMENT_TTL_HOURS. Seed/demo and API-key documents stay.
    hours = container.settings.visitor_document_ttl_hours
    if hours <= 0:
        return []
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=hours)
    removed = []
    for record in container.documents.list_documents():
        if record.owner == SHARED_OWNER or not record.owner.startswith("anon_"):
            continue
        try:
            created = datetime.fromisoformat(record.created_at.replace("Z", "+00:00"))
        except ValueError:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if created < cutoff and await container.ingestion.delete(record.document_id):
            removed.append(record.document_id)
    if removed:
        log.info("expired_documents_deleted", extra={"fields": {"count": len(removed)}})
    return removed


async def _cleanup_loop(container: Container) -> None:
    while True:
        try:
            await purge_expired_documents(container)
        except Exception:  # cleanup must never take the API down
            log.exception("cleanup_failed")
        await asyncio.sleep(max(60, container.settings.cleanup_interval_s))


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or await Container.create(settings)
        if settings.warmup_models:
            await app.state.container.warmup()
        await seed_documents(app.state.container)
        if settings.environment == "production" and not settings.public_mode and not settings.api_keys:
            log.warning("open_api", extra={"fields": {"detail": "no API_KEYS and PUBLIC_MODE off: every visitor "
                                                                 "shares one document space; set PUBLIC_MODE=true"}})
        cleanup = None
        if settings.visitor_document_ttl_hours > 0:
            cleanup = asyncio.create_task(_cleanup_loop(app.state.container), name="document-cleanup")
        log.info("startup", extra={"fields": {"env": settings.environment, "public_mode": settings.public_mode,
                                              "vector_backend": settings.resolved_vector_backend}})
        yield
        if cleanup:
            cleanup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cleanup
        await app.state.container.aclose()

    app = FastAPI(title=f"{settings.app_name} API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID", "X-Session-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        route = request.scope.get("route")
        label = getattr(route, "path", "static") if route else "unmatched"
        if label.startswith("/api"):
            metrics.inc("http_requests_total", route=label, status=str(response.status_code))
            metrics.observe("http_latency_ms", (time.perf_counter() - start) * 1000, route=label)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled_error")
        return JSONResponse(
            {"detail": "internal server error", "request_id": request_id_var.get()}, status_code=500
        )

    for module in (health, documents, query):
        app.include_router(module.router, prefix="/api")

    if settings.static_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
    return app


def __getattr__(name: str):
    # ``uvicorn app.main:app`` – build lazily so importing this module in tests has no side effects
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
