from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.deps import get_container, get_tenant, queries_left
from app.container import Container
from app.observability.metrics import metrics

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    # Liveness: the process is up.
    return {"status": "ok"}


@router.get("/ready")
async def ready(container: Container = Depends(get_container)):
    # Readiness: dependencies reachable and configured.
    checks: dict[str, dict] = {}
    try:
        checks["vector_store"] = await asyncio.wait_for(asyncio.to_thread(container.vector_store.health), 5)
    except Exception as exc:
        checks["vector_store"] = {"ok": False, "error": type(exc).__name__}
    checks["kv_store"] = {"ok": await container.kv.ping(), "backend": container.kv.backend}
    checks["llm"] = {"ok": container.llm.configured, "model": container.llm.model, **container.llm.breaker.snapshot()}
    checks["documents"] = {"ok": True, "count": len(container.documents.list_documents()), "chunks": len(container.documents)}
    healthy = all(c.get("ok") for c in checks.values())
    return JSONResponse({"status": "ready" if healthy else "degraded", "checks": checks}, status_code=200 if healthy else 503)


@router.get("/limits")
async def limits(request: Request, container: Container = Depends(get_container)):
    # What this deployment allows, and how many questions the caller has left today (for the UI).
    s = container.settings
    out = {
        "public_mode": s.public_mode,
        "max_upload_mb": s.max_upload_mb,
        "max_pdf_pages": s.max_pdf_pages,
        "max_documents_per_user": s.max_documents_per_user or None,
        "daily_queries_per_user": s.daily_queries_per_user or None,
        "visitor_document_ttl_hours": s.visitor_document_ttl_hours or None,
        "queries_left_today": None,
    }
    try:
        tenant = get_tenant(request, container)
    except HTTPException:
        return out
    out["queries_left_today"] = queries_left(container, tenant)
    return out


@router.get("/metrics")
async def get_metrics(container: Container = Depends(get_container), _tenant: str = Depends(get_tenant)):
    snapshot = metrics.snapshot()
    snapshot["llm"] = {
        "breaker": container.llm.breaker.snapshot(),
        "concurrency": container.llm.semaphore.snapshot(),
    }
    return snapshot
