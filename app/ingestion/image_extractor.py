# Page rendering + visual-page selection for multimodal ingestion.
#
# v1 rendered *every* page at 300 DPI and sent it to the vision model
# sequentially. Here we:
#
# * only send pages that actually contain visual content (``auto`` mode):
#   embedded images, many vector drawings (charts/diagrams) or almost no
#   extractable text (scanned pages),
# * render at a lower DPI capped to the vision model's useful resolution and
#   encode as JPEG (Groq rejects base64 images over 4 MB),
# * keep the rendered page on disk so citations can link to the original
#   visual, not only to the generated description,
# * run optional local OCR (``pytesseract``) when it is installed.

from __future__ import annotations

import logging
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover - older PyMuPDF
    import fitz

from app.ingestion.metadata import ParsedDocument

logger = logging.getLogger(__name__)

MAX_BASE64_BYTES = 4 * 1024 * 1024
SCANNED_PAGE_MAX_CHARS = 80


def select_visual_pages(
    document: ParsedDocument, mode: str = "auto", min_drawings: int = 25, max_pages: int = 40
) -> list[int]:
    if mode == "none":
        return []
    if mode == "all":
        return [p.page for p in document.pages][:max_pages]
    selected = [
        page.page
        for page in document.pages
        if page.has_images or page.drawing_count >= min_drawings or page.text_chars < SCANNED_PAGE_MAX_CHARS
    ]
    return selected[:max_pages]


def render_page_jpeg(pdf_path: str | Path, page_number: int, dpi: int = 150, max_side: int = 1568) -> bytes:
    # Render a 1-based page to JPEG bytes, downscaling until it fits the API limit.
    with fitz.open(pdf_path) as doc:
        page = doc[page_number - 1]
        longest = max(page.rect.width, page.rect.height) or 1.0
        zoom = min(dpi / 72.0, max_side / longest)
        quality = 85
        while True:
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            data = pix.tobytes("jpeg", jpg_quality=quality)
            if len(data) * 4 / 3 < MAX_BASE64_BYTES or zoom < 0.5:
                return data
            zoom *= 0.75
            quality = max(60, quality - 10)


def save_page_image(data: bytes, images_dir: Path, document_id: str, page_number: int) -> Path:
    target = images_dir / document_id
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"page_{page_number}.jpg"
    path.write_bytes(data)
    return path


def ocr_image(data: bytes) -> str | None:
    # Best-effort OCR. Returns None when pytesseract/tesseract is not available.
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        text = pytesseract.image_to_string(Image.open(io.BytesIO(data)))
    except Exception as exc:  # tesseract binary missing, bad image, ...
        logger.debug("OCR unavailable: %s", exc)
        return None
    text = " ".join(text.split())
    return text or None
