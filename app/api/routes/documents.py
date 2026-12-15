from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Path as PathParam, Query, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from app.api.deps import get_container, get_tenant, rate_limit, shared_owner
from app.api.schemas.request import DOCUMENT_ID_PATTERN
from app.api.schemas.response import DocumentOut, IngestResponse
from app.container import Container
from app.infrastructure.errors import IngestionError
from app.ingestion.pipeline import document_id_for
from app.services.jobs import QueueFullError

router = APIRouter(tags=["documents"])
_UNSAFE = re.compile(r"[^\w.\- ()]+")


def _safe_name(filename: str | None) -> str:
    name = Path(filename or "document.pdf").name
    name = _UNSAFE.sub("_", name).strip() or "document.pdf"
    return name[:200]


async def _save_upload(file: UploadFile, container: Container, tenant: str = "default") -> tuple[Path, str]:
    # Stream the upload to disk with a size cap; returns (path, sha256).
    limit = container.settings.max_upload_mb * 1024 * 1024
    uploads = container.settings.uploads_dir
    uploads.mkdir(parents=True, exist_ok=True)
    tmp = uploads / f".upload-{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        with open(tmp, "wb") as out:
            while block := await file.read(1 << 20):
                if size == 0 and not block.startswith(b"%PDF-"):
                    raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "file is not a PDF")
                size += len(block)
                if size > limit:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"file exceeds {container.settings.max_upload_mb} MB",
                    )
                digest.update(block)
                out.write(block)
        if size == 0:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "empty file")
        sha = digest.hexdigest()
        final = uploads / f"{document_id_for(sha, tenant)}.pdf"
        os.replace(tmp, final)
        return final, sha
    finally:
        tmp.unlink(missing_ok=True)


def _check_document_limit(container: Container, tenant: str) -> None:
    limit = container.settings.max_documents_per_user
    if limit > 0 and len(container.documents.list_documents(owner=tenant)) >= limit:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"you can keep {limit} PDFs at a time; delete one first")


async def _ingest(
    file: UploadFile, container: Container, analyze_images: bool, force: bool, tenant: str = "default"
) -> IngestResponse:
    _check_document_limit(container, tenant)
    path, sha = await _save_upload(file, container, tenant)
    try:
        report = await container.ingestion.ingest(
            path, _safe_name(file.filename), analyze_images=analyze_images, force=force, sha256=sha, owner=tenant
        )
    except IngestionError as exc:
        if not container.documents.has_document(document_id_for(sha, tenant)):
            path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    visual = report.visual_pages
    return IngestResponse(
        document_id=report.document_id,
        document_name=report.document_name,
        total_pages=report.page_count,
        total_chunks=report.text_chunks + report.image_chunks,
        image_chunks=report.image_chunks,
        already_ingested=report.already_ingested,
        visual_pages=visual,
        results=visual,
        warnings=report.warnings,
        timings_ms=report.timings_ms,
    )


@router.post(
    "/documents", response_model=IngestResponse, status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit)]
)
async def upload_document(
    file: UploadFile = File(...),
    analyze_images: bool = Query(True, description="Describe charts/figures/scanned pages with the vision model"),
    force: bool = Query(False, description="Re-ingest even if this exact file was ingested before"),
    background: bool = Query(False, description="Return 202 with a job id at once; poll GET /api/jobs/{job_id}"),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    if not background:
        return await _ingest(file, container, analyze_images, force, tenant)
    _check_document_limit(container, tenant)
    path, sha = await _save_upload(file, container, tenant)  # type and size are still checked before 202
    try:
        job = await container.jobs.submit(tenant=tenant, path=path, name=_safe_name(file.filename),
                                          analyze_images=analyze_images, force=force, sha256=sha)
    except QueueFullError as exc:
        if not container.documents.has_document(document_id_for(sha, tenant)):
            path.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc), headers={"Retry-After": "60"}) from exc
    return JSONResponse({**job, "status_url": f"/api/jobs/{job['job_id']}"}, status_code=status.HTTP_202_ACCEPTED)


@router.get("/jobs/{job_id}")
async def job_status(
    job_id: str = PathParam(..., pattern=r"^[0-9a-f]{16}$"),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    # queued -> running -> done (with the ingestion result) or failed (with the reason).
    job = await container.jobs.get(tenant, job_id)
    if job is None:  # unknown, expired or another tenant's job
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return job


@router.post("/analyze-pdf", response_model=IngestResponse, deprecated=True, dependencies=[Depends(rate_limit)])
async def analyze_pdf_legacy(
    file: UploadFile = File(...),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    # v1-compatible endpoint (same as POST /documents).
    return await _ingest(file, container, analyze_images=True, force=False, tenant=tenant)


@router.get("/documents", response_model=list[DocumentOut])
async def list_documents(container: Container = Depends(get_container), tenant: str = Depends(get_tenant)):
    container.documents.reload_if_changed()
    docs = container.documents.visible_documents(tenant, shared_owner(container))
    return [DocumentOut(**d.model_dump(), shared=d.owner != tenant) for d in docs]


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str = PathParam(..., pattern=DOCUMENT_ID_PATTERN),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    container.documents.reload_if_changed()
    if not container.documents.is_owned_by(document_id, tenant) and container.documents.is_visible_to(
        document_id, tenant, shared_owner(container)
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "demo documents are read-only")
    # Another tenant's document gets the same 404 as a missing one.
    if not container.documents.is_owned_by(document_id, tenant) or not await container.ingestion.delete(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")


@router.get("/documents/{document_id}/pages/{page}/image")
async def page_image(
    document_id: str = PathParam(..., pattern=DOCUMENT_ID_PATTERN),
    page: int = PathParam(..., ge=1, le=10000),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    container.documents.reload_if_changed()
    if not container.documents.is_visible_to(document_id, tenant, shared_owner(container)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "image not found")
    path = container.settings.images_dir / document_id / f"page_{page}.jpg"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "image not found")
    return FileResponse(path, media_type="image/jpeg")
