# Document ingestion: parse → chunk → embed → index → (optional) visual pages.
#
# * idempotent: the document id is derived from the file's SHA-256, so
#   re-uploading the same PDF is a no-op unless ``force=True``;
# * atomic: if the vector upsert fails, partially written vectors are deleted
#   and nothing is registered (v1 silently skipped failed batches);
# * CPU-heavy steps run in worker threads so the event loop stays responsive;
# * visual pages are described with bounded concurrency and indexed as
#   ``modality="image"`` chunks that keep a link to the rendered page.

from __future__ import annotations

import asyncio
import hashlib
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.generation.vision import VisionService
from app.infrastructure.concurrency import gather_bounded
from app.infrastructure.errors import IngestionError
from app.ingestion.chunker import Chunker
from app.ingestion.image_extractor import ocr_image, render_page_jpeg, save_page_image, select_visual_pages
from app.ingestion.metadata import Chunk, DocumentRecord, ParsedDocument
from app.ingestion.pdf_parser import InvalidPDFError, parse_pdf, validate_pdf
from app.observability.logger import get_logger
from app.observability.metrics import metrics
from app.retrieval.embeddings import Embedder
from app.retrieval.vector_store import VectorStore
from app.storage.document_store import DocumentStore

log = get_logger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def document_id_for(sha256: str, owner: str = "default") -> str:
    # Stable 16-hex document id.
    #
    # The default tenant keeps the v2 id (first 16 hex of the file hash), so
    # existing data stays valid. Other tenants get an id derived from tenant +
    # hash: two tenants uploading the same file get separate documents, and one
    # tenant deleting it never removes the other's copy.
    if owner == "default":
        return sha256[:16]
    return hashlib.sha256(f"{owner}:{sha256}".encode()).hexdigest()[:16]


def page_image_url(document_id: str, page: int) -> str:
    return f"/api/documents/{document_id}/pages/{page}/image"


@dataclass
class IngestReport:
    document_id: str
    document_name: str
    page_count: int
    text_chunks: int
    image_chunks: int = 0
    already_ingested: bool = False
    visual_pages: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _pages(pages: list[int], limit: int = 10) -> str:
    shown = ", ".join(str(p) for p in pages[:limit])
    return shown + (f" and {len(pages) - limit} more" if len(pages) > limit else "")


class IngestionService:
    def __init__(
        self,
        documents: DocumentStore,
        embedder: Embedder,
        vector_store: VectorStore,
        settings: Settings,
        vision: VisionService | None = None,
    ) -> None:
        self.documents = documents
        self.embedder = embedder
        self.vector_store = vector_store
        self.s = settings
        self.vision = vision
        self._lock = asyncio.Lock()  # one ingestion at a time: protects the store and the models

    def _chunker(self) -> Chunker:
        return Chunker(
            strategy=self.s.chunk_strategy,
            chunk_size=self.s.chunk_size,
            chunk_overlap=self.s.chunk_overlap,
            parent_chunk_size=self.s.parent_chunk_size,
            min_chunk_chars=self.s.min_chunk_chars,
            embedding_model=self.embedder.model_name,
        )

    async def _index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = await asyncio.to_thread(self.embedder.embed_documents, [c.embedding_text() for c in chunks])
        try:
            await asyncio.to_thread(self.vector_store.upsert, chunks, vectors)
        except Exception as exc:
            try:
                await asyncio.to_thread(self.vector_store.delete, [c.chunk_id for c in chunks])
            except Exception:
                log.exception("rollback_failed")
            raise IngestionError(f"vector upsert failed: {exc}") from exc

    async def ingest(
        self,
        pdf_path: Path,
        document_name: str,
        *,
        analyze_images: bool = True,
        force: bool = False,
        sha256: str | None = None,
        owner: str = "default",
    ) -> IngestReport:
        total_start = time.perf_counter()
        sha256 = sha256 or await asyncio.to_thread(sha256_file, pdf_path)
        document_id = document_id_for(sha256, owner)
        async with self._lock:
            existing = self.documents.get_document(document_id)
            if existing and not force:
                return IngestReport(
                    document_id=document_id,
                    document_name=existing.document_name,
                    page_count=existing.page_count,
                    text_chunks=existing.chunk_count - existing.image_chunk_count,
                    image_chunks=existing.image_chunk_count,
                    already_ingested=True,
                )
            if existing:
                await self._delete_unlocked(document_id, keep_file=True)

            timings: dict[str, float] = {}
            start = time.perf_counter()
            try:
                await asyncio.to_thread(validate_pdf, pdf_path, self.s.max_pdf_pages)
                parsed: ParsedDocument = await asyncio.to_thread(
                    parse_pdf, pdf_path, extract_tables=self.s.pdf_extract_tables, ocr=self.s.ocr_backend,
                    ocr_language=self.s.ocr_language, ocr_dpi=self.s.ocr_dpi)
            except InvalidPDFError as exc:
                raise IngestionError(str(exc)) from exc
            except Exception as exc:
                raise IngestionError(f"could not parse PDF: {exc}") from exc
            timings["parse_ms"] = round((time.perf_counter() - start) * 1000, 1)

            start = time.perf_counter()
            chunks, parents = self._chunker().chunk(parsed, document_id, document_name)
            timings["chunk_ms"] = round((time.perf_counter() - start) * 1000, 1)

            vision_ready = analyze_images and self.vision is not None and self.vision.llm.configured
            if not chunks and not vision_ready:
                raise IngestionError(
                    "No extractable text found (scanned PDF?). Install an OCR engine (Tesseract, or "
                    "`pip install rapidocr_onnxruntime`) or configure GROQ_API_KEY so pages can be read by the vision model."
                )

            start = time.perf_counter()
            await self._index(chunks)
            timings["embed_index_ms"] = round((time.perf_counter() - start) * 1000, 1)

            record = DocumentRecord(
                document_id=document_id,
                document_name=document_name,
                sha256=sha256,
                page_count=parsed.page_count,
                chunk_count=len(chunks),
                strategy=self.s.chunk_strategy,
                embedding_model=self.embedder.model_name,
                file_path=str(pdf_path),
                owner=owner,
            )
            self.documents.add_document(record, chunks, parents)

            report = IngestReport(
                document_id=document_id,
                document_name=document_name,
                page_count=parsed.page_count,
                text_chunks=len(chunks),
            )
            if parsed.ocr_pages:
                report.warnings.append(
                    f"Read {len(parsed.ocr_pages)} scanned page(s) with OCR ({parsed.ocr_backend}): "
                    f"{_pages(parsed.ocr_pages)}. OCR text can contain recognition errors."
                )
            missed = sorted(set(parsed.scanned_pages) - set(parsed.ocr_pages))
            if missed:
                report.warnings.append(
                    f"{len(missed)} scanned page(s) have no text layer and were not OCR'd: {_pages(missed)}. "
                    "Install Tesseract or `pip install rapidocr_onnxruntime` to index them."
                )
            if parsed.hidden_text_spans:
                report.warnings.append(
                    f"Ignored {parsed.hidden_text_spans} invisible text fragment(s) (white or under 2 pt). "
                    "Hidden text is a common way to plant instructions for an AI."
                )
            if analyze_images and not vision_ready:
                report.warnings.append("Image analysis skipped: GROQ_API_KEY not configured.")
            if vision_ready:
                start = time.perf_counter()
                await self._ingest_visuals(pdf_path, parsed, record, report)
                timings["vision_ms"] = round((time.perf_counter() - start) * 1000, 1)

        timings["total_ms"] = round((time.perf_counter() - total_start) * 1000, 1)
        report.timings_ms = timings
        metrics.inc("documents_ingested_total")
        metrics.observe("ingest_latency_ms", timings["total_ms"])
        log.info(
            "document_ingested",
            extra={
                "fields": {
                    "document_id": document_id,
                    "pages": report.page_count,
                    "text_chunks": report.text_chunks,
                    "image_chunks": report.image_chunks,
                    **timings,
                }
            },
        )
        return report

    async def _ingest_visuals(self, pdf_path: Path, parsed: ParsedDocument, record: DocumentRecord, report: IngestReport):
        pages = select_visual_pages(
            parsed, self.s.vision_page_mode, self.s.vision_min_drawings, self.s.vision_max_pages
        )
        if not pages:
            return

        async def describe(page: int) -> tuple[int, str, Path]:
            data = await asyncio.to_thread(render_page_jpeg, pdf_path, page, self.s.vision_dpi, self.s.vision_max_side)
            path = await asyncio.to_thread(save_page_image, data, self.s.images_dir, record.document_id, page)
            ocr_text = await asyncio.to_thread(ocr_image, data)
            description, _tokens = await self.vision.describe_page(data, ocr_text)
            return page, description, path

        results = await gather_bounded([describe(p) for p in pages], self.s.vision_max_concurrency)
        image_chunks: list[Chunk] = []
        next_index = record.chunk_count
        for page, result in zip(pages, results):
            if isinstance(result, BaseException):
                report.visual_pages.append({"page": page, "explanation": None, "error": type(result).__name__})
                continue
            _, description, path = result
            report.visual_pages.append(
                {"page": page, "explanation": description, "image_url": page_image_url(record.document_id, page)}
            )
            if not description or "NO_VISUAL_CONTENT" in description:
                continue
            image_chunks.append(
                Chunk(
                    chunk_id=f"{record.document_id}-p{page}-img",
                    document_id=record.document_id,
                    document_name=record.document_name,
                    page=page,
                    chunk_index=next_index,
                    text=f"Visual content on page {page}: {description}",
                    modality="image",
                    image_path=str(path),
                    strategy="vision",
                    embedding_model=self.embedder.model_name,
                )
            )
            next_index += 1
        if image_chunks:
            await self._index(image_chunks)
            self.documents.add_chunks(record.document_id, image_chunks)
        report.image_chunks = len(image_chunks)

    async def _delete_unlocked(self, document_id: str, keep_file: bool = False) -> bool:
        record = self.documents.get_document(document_id)
        if record is None:
            return False
        chunk_ids = self.documents.remove_document(document_id)
        if chunk_ids:
            await asyncio.to_thread(self.vector_store.delete, chunk_ids)
        shutil.rmtree(self.s.images_dir / document_id, ignore_errors=True)
        if not keep_file and record.file_path:
            Path(record.file_path).unlink(missing_ok=True)
        return True

    async def delete(self, document_id: str) -> bool:
        async with self._lock:
            deleted = await self._delete_unlocked(document_id)
        if deleted:
            metrics.inc("documents_deleted_total")
        return deleted
