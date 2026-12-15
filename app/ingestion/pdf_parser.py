# Layout-aware PDF text extraction with PyMuPDF.
#
# Unlike v1 (``pypdf`` ``extract_text`` per page) this keeps enough layout
# information to recover structure:
#
# * font size / bold → heading detection (for structure-aware chunking)
# * repeated running headers/footers and bare page numbers are removed
# * hyphenated line breaks are re-joined
# * per-page visual signals (embedded images, vector drawings, text density)
#   are recorded so the multimodal step only sends pages that need it
# * tables are detected and kept as Markdown tables (one row per line, header
#   first) instead of a jumble of cell fragments
# * scanned pages (no text layer) are read with OCR: Tesseract through PyMuPDF
#   when it is installed, otherwise RapidOCR (pip only) when that is installed

from __future__ import annotations

import logging
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover - older PyMuPDF
    import fitz

from app.ingestion.metadata import ParsedDocument, ParsedPage, TextBlock

_BOLD_FLAG = 1 << 4
_NUMBERED_HEADING = re.compile(
    r"^((\d+(\.\d+)*\.?)|([IVXLC]+\.)|(chapter|section|part|appendix)\s+[\w.]+)\s+\S",
    re.IGNORECASE,
)
_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
_WS = re.compile(r"[ \t ]+")


_WHITE = 0xFFFFFF
_MIN_VISIBLE_SIZE = 2.0
_TABLE_LINE = -1.0  # size marker for a table placeholder in the line stream
_SCANNED_MAX_CHARS = 20  # a page with images and at most this much text is treated as scanned

log = logging.getLogger(__name__)


# tables
def _cell(value) -> str:
    return " ".join(str(value or "").split()).replace("|", "/")


def table_to_markdown(rows: list[list]) -> str | None:
    # Markdown table from extracted rows; None for things that are not really tables (1 row or 1 column).
    rows = [[_cell(c) for c in row] for row in rows if any(_cell(c) for c in row)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    merged: list[list[str]] = []
    for row in rows:  # a row with an empty first cell is wrapped text of the row above
        if merged and len(merged) > 1 and not row[0]:
            merged[-1] = [f"{a} {b}".strip() for a, b in zip(merged[-1], row)]
        else:
            merged.append(row)
    rows = merged
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _find_tables(page) -> list[tuple[tuple[float, float, float, float], str]]:
    try:
        found = page.find_tables()
    except Exception:  # pragma: no cover - table detection is best effort
        return []
    out = []
    for table in getattr(found, "tables", []):
        try:
            markdown = table_to_markdown(table.extract())
        except Exception:  # pragma: no cover
            continue
        if markdown:
            out.append((tuple(table.bbox), markdown))
    return out


def _inside(bbox, rect) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return rect[0] - 1 <= cx <= rect[2] + 1 and rect[1] - 1 <= cy <= rect[3] + 1


# OCR
@lru_cache(maxsize=1)
def _tesseract_ready() -> bool:
    try:
        return bool(fitz.get_tessdata())
    except Exception:
        return False


@lru_cache(maxsize=1)
def _rapidocr():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    return RapidOCR()


def ocr_backend(preference: str = "auto") -> str | None:
    # Which OCR engine is usable: 'tesseract', 'rapidocr' or None.
    if preference == "off":
        return None
    if preference in ("auto", "tesseract") and _tesseract_ready():
        return "tesseract"
    if preference in ("auto", "rapidocr") and _rapidocr() is not None:
        return "rapidocr"
    return None


def _ocr_lines(page, backend: str, language: str, dpi: int) -> list[tuple[str, float]]:
    # (text, y position 0..1) for each OCR'd line of a page.
    height = page.rect.height or 1.0
    if backend == "tesseract":
        textpage = page.get_textpage_ocr(language=language, dpi=dpi, full=True)
        out = []
        for block in page.get_text("dict", textpage=textpage).get("blocks", []):
            for line in block.get("lines", []):
                text = _clean(" ".join(s.get("text", "") for s in line.get("spans", [])))
                if text:
                    out.append((text, line["bbox"][1] / height))
        return out
    engine = _rapidocr()
    pix = page.get_pixmap(dpi=dpi)
    result, _ = engine(pix.tobytes("png"))
    scale = 72.0 / dpi
    lines = []
    for box, text, _score in result or []:
        text = _clean(text)
        if text:
            top = min(pt[1] for pt in box) * scale
            lines.append((text, top / height))
    return sorted(lines, key=lambda t: t[1])


class _Backgrounds:
    # Dark filled shapes and images on a page, computed only if a white span needs checking.

    def __init__(self, page) -> None:
        self.page = page
        self._rects: list | None = None

    def covers(self, bbox) -> bool:
        if self._rects is None:
            rects = []
            try:
                for drawing in self.page.get_drawings():
                    fill = drawing.get("fill")
                    if fill and sum(fill[:3]) < 2.4:  # anything but (near) white
                        rects.append(fitz.Rect(drawing["rect"]))
                rects += [fitz.Rect(info["bbox"]) for info in self.page.get_image_info()]
            except Exception:  # pragma: no cover - malformed content: treat white text as visible
                rects = [self.page.rect]
            self._rects = rects
        box = fitz.Rect(bbox)
        return any(rect.intersects(box) for rect in self._rects)


def _invisible(span: dict, backgrounds: _Backgrounds) -> bool:
    # Text a reader cannot see: < 2 pt, or white with nothing dark behind it.
    #
    # Such text is a common way to hide instructions for an AI in a document,
    # so it is never passed to the model. White text on a dark banner or image
    # is kept.
    if not span.get("text", "").strip():
        return False
    if span.get("size", 10.0) < _MIN_VISIBLE_SIZE:
        return True
    return span.get("color") == _WHITE and not backgrounds.covers(span["bbox"])


def _clean(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _join_lines(lines: list[str]) -> str:
    # Join wrapped lines, repairing words hyphenated across line breaks.
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        else:
            out = f"{out} {line}"
    return out


def _is_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    words = text.split()
    if not words or len(words) > 15 or len(text) > 120:
        return False
    if text.endswith((".", ",", ";")) or _PAGE_NUMBER.match(text):
        return False
    if not any(ch.isalpha() for ch in text):
        return False
    if size >= body_size * 1.18:
        return True
    if bold and size >= body_size * 0.95 and len(words) <= 12:
        return True
    if _NUMBERED_HEADING.match(text) and len(words) <= 10 and (bold or size > body_size):
        return True
    return False


def _assemble_blocks(
    page_no: int, lines: list[tuple[str, float, bool, float, int]], running: set[str], body_size: float
) -> list[TextBlock]:
    # Group classified lines into heading / paragraph blocks, dropping running headers and page numbers.
    blocks: list[TextBlock] = []
    body: list[str] = []
    heading: list[str] = []
    current_block = None

    def flush_body() -> None:
        if body:
            blocks.append(TextBlock(page=page_no, kind="body", text=_join_lines(body)))
            body.clear()

    def flush_heading() -> None:
        if heading:
            blocks.append(TextBlock(page=page_no, kind="heading", text=" ".join(heading)))
            heading.clear()

    for text, size, bold, y_rel, block_no in lines:
        if size == _TABLE_LINE:  # a detected table: its own block, never merged with prose
            flush_heading()
            flush_body()
            blocks.append(TextBlock(page=page_no, kind="table", text=text))
            current_block = None
            continue
        in_margin = y_rel < 0.08 or y_rel > 0.92
        if in_margin and (re.sub(r"\d+", "#", text.lower()) in running or _PAGE_NUMBER.match(text)):
            continue
        if _is_heading(text, size, bold, body_size):
            flush_body()
            heading.append(text)
        else:
            flush_heading()
            if current_block is not None and block_no != current_block:
                flush_body()
            body.append(text)
        current_block = block_no
    flush_heading()
    flush_body()
    return blocks


class InvalidPDFError(ValueError):
    # The file cannot or should not be ingested; the message is safe to show the user.
    pass


def _open(path: str | Path):
    # Open from bytes, not by path: on Windows a PDF that failed to open could stay locked by a half-built
    # document object, so the upload could not be deleted afterwards (PermissionError, WinError 32).
    return fitz.open(stream=Path(path).read_bytes(), filetype="pdf")


def validate_pdf(path: str | Path, max_pages: int = 500) -> int:
    # Cheap checks before parsing: opens, not password-protected, has pages, within the page limit.
    try:
        doc = _open(path)
    except Exception as exc:
        raise InvalidPDFError("the file is not a readable PDF (corrupted or truncated)") from exc
    with doc:
        if doc.needs_pass:
            raise InvalidPDFError("the PDF is password-protected; remove the password and upload it again")
        if doc.page_count == 0:
            raise InvalidPDFError("the PDF has no pages")
        if doc.page_count > max_pages:
            raise InvalidPDFError(f"the PDF has {doc.page_count} pages; the limit is {max_pages}")
        return doc.page_count


def parse_pdf(path: str | Path, *, extract_tables: bool = True, ocr: str = "auto", ocr_language: str = "eng",
              ocr_dpi: int = 300) -> ParsedDocument:
    backend = ocr_backend(ocr)
    scanned: list[int] = []
    ocr_done: list[int] = []
    with _open(path) as doc:
        raw_pages: list[tuple[int, float, list[tuple[str, float, bool, float, int]]]] = []
        size_weights: Counter[float] = Counter()
        margin_text: Counter[str] = Counter()
        visuals: dict[int, tuple[bool, int]] = {}
        hidden = 0

        for index, page in enumerate(doc):
            backgrounds = _Backgrounds(page)
            height = page.rect.height or 1.0
            lines_out: list[tuple[str, float, bool, float, int]] = []
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            tables = _find_tables(page) if extract_tables else []
            seen_margin: set[str] = set()
            for block_no, block in enumerate(page_dict.get("blocks", [])):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    if tables and any(_inside(line["bbox"], rect) for rect, _ in tables):
                        continue  # the table's Markdown version replaces its cell fragments
                    all_spans = [s for s in line.get("spans", []) if not _invisible(s, backgrounds)]
                    hidden += len(line.get("spans", [])) - len(all_spans)
                    # Font size / bold come from spans that carry visible text...
                    spans = [s for s in all_spans if s.get("text", "").strip()]
                    if not spans:
                        continue
                    # ...but the text must keep whitespace-only spans: many PDF
                    # producers store each inter-word space as its own span, and
                    # dropping them glued words together ("BirlaInstituteof...").
                    text = _clean("".join(s.get("text", "") for s in all_spans))
                    if not text:
                        continue
                    size = round(max(s["size"] for s in spans), 1)
                    bold = all(
                        (s.get("flags", 0) & _BOLD_FLAG) or "bold" in s.get("font", "").lower()
                        for s in spans
                    )
                    y_rel = line["bbox"][1] / height
                    lines_out.append((text, size, bool(bold), y_rel, block_no))
                    size_weights[size] += len(text)
                    if y_rel < 0.08 or y_rel > 0.92:
                        key = re.sub(r"\d+", "#", text.lower())
                        if key not in seen_margin:
                            seen_margin.add(key)
                            margin_text[key] += 1
            for rect, markdown in tables:  # place each table where it sits on the page
                y_top = rect[1] / height
                at = next((i for i, line in enumerate(lines_out) if line[3] > y_top), len(lines_out))
                lines_out.insert(at, (markdown, _TABLE_LINE, False, y_top, -1))
            try:
                drawings = len(page.get_drawings())
            except Exception:  # pragma: no cover - malformed vector content
                drawings = 0
            has_images = bool(page.get_images(full=True))
            text_len = sum(len(line[0]) for line in lines_out)
            if has_images and text_len <= _SCANNED_MAX_CHARS:  # no text layer: a scanned page
                scanned.append(index + 1)
                if backend:
                    try:
                        ocr_lines = _ocr_lines(page, backend, ocr_language, ocr_dpi)
                    except Exception as exc:  # OCR must never break ingestion
                        log.warning("ocr_failed page=%s backend=%s error=%s", index + 1, backend, type(exc).__name__)
                        ocr_lines = []
                    if ocr_lines:
                        ocr_done.append(index + 1)
                        # one paragraph per OCR line block; OCR gives no reliable font sizes
                        lines_out = [(text, 0.0, False, y, 0) for text, y in ocr_lines]
            visuals[index + 1] = (has_images, drawings)
            raw_pages.append((index + 1, height, lines_out))

    body_size = size_weights.most_common(1)[0][0] if size_weights else 10.0
    page_total = len(raw_pages)
    repeat_threshold = max(3, int(page_total * 0.5))
    running = {text for text, count in margin_text.items() if count >= repeat_threshold}

    pages: list[ParsedPage] = []
    for page_no, _height, lines in raw_pages:
        blocks = _assemble_blocks(page_no, lines, running, body_size)
        has_images, drawings = visuals.get(page_no, (False, 0))
        pages.append(
            ParsedPage(
                page=page_no,
                blocks=blocks,
                has_images=has_images,
                drawing_count=drawings,
                text_chars=sum(len(b.text) for b in blocks),
                ocr=page_no in ocr_done,
                tables=sum(b.kind == "table" for b in blocks),
            )
        )
    return ParsedDocument(pages=pages, hidden_text_spans=hidden, scanned_pages=scanned, ocr_pages=ocr_done,
                          ocr_backend=backend if ocr_done else None)
