# Data models shared by ingestion, storage, retrieval and verification.

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["text", "image"]
ChunkStrategy = Literal["recursive", "structure", "parent_child"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TextBlock(BaseModel):
    page: int
    kind: Literal["heading", "body", "table"]  # table: Markdown rows with a header line
    text: str


class ParsedPage(BaseModel):
    page: int  # 1-based
    blocks: list[TextBlock] = Field(default_factory=list)
    has_images: bool = False
    drawing_count: int = 0
    text_chars: int = 0
    ocr: bool = False  # text came from OCR (the page had no text layer)
    tables: int = 0

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


class ParsedDocument(BaseModel):
    pages: list[ParsedPage]
    hidden_text_spans: int = 0  # invisible text the parser ignored (white or < 2 pt): a prompt-injection trick
    scanned_pages: list[int] = Field(default_factory=list)  # pages with no text layer
    ocr_pages: list[int] = Field(default_factory=list)  # of those, pages whose text was recovered by OCR
    ocr_backend: str | None = None  # "tesseract" | "rapidocr" | None (OCR unavailable or off)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text_chars(self) -> int:
        return sum(page.text_chars for page in self.pages)


class Chunk(BaseModel):
    # The unit that is embedded, indexed, retrieved and cited.

    chunk_id: str
    document_id: str
    document_name: str
    page: int
    page_end: int | None = None
    section: str | None = None
    chunk_index: int
    parent_chunk_id: str | None = None
    text: str
    modality: Modality = "text"
    image_path: str | None = None
    strategy: str = "structure"
    embedding_model: str = ""

    def embedding_text(self) -> str:
        # Text used for embeddings/BM25: the section title adds useful context.
        if self.section and not self.text.startswith(self.section):
            return f"{self.section}\n{self.text}"
        return self.text

    def vector_metadata(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page": self.page,
            "section": self.section or "",
            "modality": self.modality,
            "chunk_index": self.chunk_index,
            "embedding_model": self.embedding_model,
            # Pinecone metadata is capped at 40KB per vector; text is a convenience copy.
            "text": self.text[:2000],
        }


class ParentChunk(BaseModel):
    parent_chunk_id: str
    document_id: str
    page: int
    section: str | None = None
    text: str


class DocumentRecord(BaseModel):
    document_id: str
    document_name: str
    sha256: str
    page_count: int
    chunk_count: int
    image_chunk_count: int = 0
    strategy: str
    embedding_model: str
    file_path: str | None = None
    # Tenant that uploaded the document. Records written before this field
    # existed load as "default" (the tenant used when API_KEYS is unset).
    owner: str = "default"
    created_at: str = Field(default_factory=utc_now)
