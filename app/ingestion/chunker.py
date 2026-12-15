# Configurable chunking strategies.
#
# * ``recursive``    – v1 baseline: fixed-size recursive character splitting per page.
# * ``structure``    – never crosses a heading or a page boundary; every chunk
#                      carries its section title (default).
# * ``parent_child`` – small child chunks are indexed for precise retrieval, the
#                      larger parent section is handed to the LLM as context.
#
# The recursive splitter is implemented here (v1 imported
# ``langchain_text_splitters`` without listing it in requirements.txt).

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.metadata import Chunk, ParentChunk, ParsedDocument

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


class RecursiveTextSplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int, separators=DEFAULT_SEPARATORS) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        return [c for c in (piece.strip() for piece in self._split(text, self.separators)) if c]

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        separator, remaining = "", ()
        for index, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator, remaining = candidate, separators[index + 1 :]
                break
        if separator:
            # keep the separator attached to the end of each piece
            pieces = [p for p in re.split(f"(?<={re.escape(separator)})", text) if p]
        else:
            pieces = list(text)

        output: list[str] = []
        good: list[str] = []
        for piece in pieces:
            if len(piece) <= self.chunk_size:
                good.append(piece)
                continue
            if good:
                output.extend(self._merge(good))
                good = []
            output.extend(self._split(piece, remaining) if remaining else self._merge(list(piece)))
        if good:
            output.extend(self._merge(good))
        return output

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        window: list[str] = []
        total = 0
        for piece in pieces:
            if window and total + len(piece) > self.chunk_size:
                chunks.append("".join(window))
                while window and (total > self.chunk_overlap or total + len(piece) > self.chunk_size):
                    total -= len(window[0])
                    window.pop(0)
            window.append(piece)
            total += len(piece)
        if window:
            chunks.append("".join(window))
        return chunks


def split_table(markdown: str, size: int) -> list[str]:
    # Split a Markdown table into pieces of about ``size`` characters by whole rows, repeating the header.
    lines = markdown.split("\n")
    if len(lines) <= 2 or len(markdown) <= size:
        return [markdown]
    header, rows = lines[:2], lines[2:]
    pieces, current = [], list(header)
    for row in rows:
        if len(current) > 2 and len("\n".join(current + [row])) > size:
            pieces.append("\n".join(current))
            current = list(header)
        current.append(row)
    pieces.append("\n".join(current))
    return pieces


@dataclass
class _Unit:
    # Contiguous body text under one heading on one page.

    page: int
    section: str | None
    paragraphs: list[str]
    table: bool = False  # a Markdown table: split by rows, header repeated in every piece

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)


class Chunker:
    def __init__(
        self,
        strategy: str = "structure",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        parent_chunk_size: int = 2000,
        min_chunk_chars: int = 40,
        embedding_model: str = "",
    ) -> None:
        if strategy not in {"recursive", "structure", "parent_child"}:
            raise ValueError(f"unknown chunk strategy: {strategy}")
        self.strategy = strategy
        self.min_chunk_chars = min_chunk_chars
        self.embedding_model = embedding_model
        self.child_splitter = RecursiveTextSplitter(chunk_size, chunk_overlap)
        self.parent_splitter = RecursiveTextSplitter(
            max(parent_chunk_size, chunk_size + 1), min(chunk_overlap, parent_chunk_size // 10)
        )

    # public API
    def chunk(
        self, document: ParsedDocument, document_id: str, document_name: str
    ) -> tuple[list[Chunk], list[ParentChunk]]:
        if self.strategy == "recursive":
            return self._recursive(document, document_id, document_name), []
        units = self._units(document)
        if self.strategy == "structure":
            return self._structure(units, document_id, document_name), []
        return self._parent_child(units, document_id, document_name)

    # helpers
    def _make_chunk(self, document_id, document_name, page, section, index, text, parent=None) -> Chunk:
        return Chunk(
            chunk_id=f"{document_id}-p{page}-c{index}",
            document_id=document_id,
            document_name=document_name,
            page=page,
            section=section,
            chunk_index=index,
            parent_chunk_id=parent,
            text=text,
            strategy=self.strategy,
            embedding_model=self.embedding_model,
        )

    def _units(self, document: ParsedDocument) -> list[_Unit]:
        units: list[_Unit] = []
        section: str | None = None
        for page in document.pages:
            current = _Unit(page=page.page, section=section, paragraphs=[])
            for block in page.blocks:
                if block.kind == "heading":
                    if current.paragraphs:
                        units.append(current)
                    section = block.text
                    current = _Unit(page=page.page, section=section, paragraphs=[])
                elif block.kind == "table":  # tables become their own unit so rows are never cut mid-table
                    if current.paragraphs:
                        units.append(current)
                    units.append(_Unit(page=page.page, section=section, paragraphs=[block.text], table=True))
                    current = _Unit(page=page.page, section=section, paragraphs=[])
                else:
                    current.paragraphs.append(block.text)
            if current.paragraphs:
                units.append(current)
        return units

    def _recursive(self, document, document_id, document_name) -> list[Chunk]:
        chunks: list[Chunk] = []
        section: str | None = None
        for page in document.pages:
            page_section = section
            for block in page.blocks:
                if block.kind == "heading":
                    section = block.text
            for text in self.child_splitter.split(page.text):
                if len(text) >= self.min_chunk_chars:
                    chunks.append(
                        self._make_chunk(document_id, document_name, page.page, page_section, len(chunks), text)
                    )
        return chunks

    def _pieces(self, unit: _Unit, size: int, splitter: RecursiveTextSplitter) -> list[str]:
        return split_table(unit.text, size) if unit.table else splitter.split(unit.text)

    def _structure(self, units, document_id, document_name) -> list[Chunk]:
        chunks: list[Chunk] = []
        for unit in units:
            for text in self._pieces(unit, self.child_splitter.chunk_size, self.child_splitter):
                if len(text) >= self.min_chunk_chars:
                    chunks.append(
                        self._make_chunk(document_id, document_name, unit.page, unit.section, len(chunks), text)
                    )
        return chunks

    def _parent_child(self, units, document_id, document_name) -> tuple[list[Chunk], list[ParentChunk]]:
        chunks: list[Chunk] = []
        parents: list[ParentChunk] = []
        for unit in units:
            for parent_text in self._pieces(unit, self.parent_splitter.chunk_size, self.parent_splitter):
                if len(parent_text) < self.min_chunk_chars:
                    continue
                parent_id = f"{document_id}-p{unit.page}-parent{len(parents)}"
                parents.append(
                    ParentChunk(
                        parent_chunk_id=parent_id,
                        document_id=document_id,
                        page=unit.page,
                        section=unit.section,
                        text=parent_text,
                    )
                )
                children = (split_table(parent_text, self.child_splitter.chunk_size) if unit.table
                            else self.child_splitter.split(parent_text))
                for child_text in children:
                    if len(child_text) >= self.min_chunk_chars:
                        chunks.append(
                            self._make_chunk(
                                document_id, document_name, unit.page, unit.section, len(chunks), child_text, parent_id
                            )
                        )
        return chunks, parents
