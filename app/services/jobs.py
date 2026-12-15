from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.infrastructure.errors import IngestionError
from app.observability.logger import get_logger

log = get_logger(__name__)


class QueueFullError(Exception):
    pass


@dataclass
class _Job:
    job_id: str
    tenant: str
    path: Path
    name: str
    analyze_images: bool
    force: bool
    sha256: str


class IngestJobs:
    def __init__(self, ingestion, documents, kv, workers: int = 1, max_queue: int = 20, ttl_s: int = 86_400) -> None:
        self.ingestion = ingestion
        self.documents = documents
        self.kv = kv
        self.workers = max(1, workers)
        self.ttl_s = ttl_s
        self._queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=max(1, max_queue))
        self._tasks: list[asyncio.Task] = []

    @staticmethod
    def _key(tenant: str, job_id: str) -> str:
        return f"job:{tenant}:{job_id}"

    async def _save(self, job: _Job, **fields) -> dict:
        record = {"job_id": job.job_id, "document_name": job.name, "updated_at": time.time(), **fields}
        await self.kv.set(self._key(job.tenant, job.job_id), json.dumps(record), ttl_s=self.ttl_s)
        return record

    def _ensure_started(self) -> None:
        self._tasks = [t for t in self._tasks if not t.done()]
        while len(self._tasks) < self.workers:
            self._tasks.append(asyncio.create_task(self._worker(), name="ingest-worker"))

    async def submit(self, *, tenant: str, path: Path, name: str, analyze_images: bool, force: bool, sha256: str) -> dict:
        job = _Job(uuid.uuid4().hex[:16], tenant, path, name, analyze_images, force, sha256)
        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise QueueFullError("too many uploads are waiting; try again in a minute") from exc
        self._ensure_started()
        return await self._save(job, status="queued", position=self._queue.qsize())

    async def get(self, tenant: str, job_id: str) -> dict | None:
        raw = await self.kv.get(self._key(tenant, job_id))
        return json.loads(raw) if raw else None

    async def _worker(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                await self._run(job)
            finally:
                self._queue.task_done()

    async def _run(self, job: _Job) -> None:
        start = time.perf_counter()
        await self._save(job, status="running")
        try:
            report = await self.ingestion.ingest(job.path, job.name, analyze_images=job.analyze_images, force=job.force,
                                                 sha256=job.sha256, owner=job.tenant)
        except IngestionError as exc:
            await self._save(job, status="failed", error=str(exc))
            self._discard_upload(job)
            return
        except Exception as exc:  # never let one bad file kill the worker
            log.exception("ingest_job_failed", extra={"fields": {"job_id": job.job_id}})
            await self._save(job, status="failed", error=f"internal error ({type(exc).__name__})")
            self._discard_upload(job)
            return
        await self._save(
            job, status="done", seconds=round(time.perf_counter() - start, 1),
            result={"document_id": report.document_id, "document_name": report.document_name,
                    "total_pages": report.page_count, "total_chunks": report.text_chunks + report.image_chunks,
                    "already_ingested": report.already_ingested, "warnings": report.warnings},
        )

    def _discard_upload(self, job: _Job) -> None:
        from app.ingestion.pipeline import document_id_for

        if not self.documents.has_document(document_id_for(job.sha256, job.tenant)):
            job.path.unlink(missing_ok=True)

    async def join(self) -> None:
        await self._queue.join()

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
