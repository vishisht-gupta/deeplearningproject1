# Tables become Markdown tables; scanned pages are read with OCR (when an OCR engine is installed).

from __future__ import annotations

import pytest

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from app.ingestion import pdf_parser
from app.ingestion.chunker import Chunker, split_table
from app.ingestion.pdf_parser import parse_pdf, table_to_markdown


def test_table_to_markdown_merges_wrapped_rows_and_rejects_non_tables():
    rows = [["Name", "Type", "Width"], ["a", "integer", "4"], ["", "(signed)", ""], ["x", "float", "8"]]
    assert table_to_markdown(rows) == (
        "| Name | Type | Width |\n| --- | --- | --- |\n| a | integer (signed) | 4 |\n| x | float | 8 |")
    assert table_to_markdown([["only one row", "x"]]) is None
    assert table_to_markdown([["a"], ["b"], ["c"]]) is None  # one column is a list, not a table
    assert "a/b" in table_to_markdown([["h1", "h2"], ["a|b", "c"]])  # pipes would break the Markdown table


def test_split_table_repeats_the_header_in_every_piece():
    table = "| k | v |\n| --- | --- |\n" + "\n".join(f"| key{i} | value number {i} |" for i in range(40))
    pieces = split_table(table, 200)
    assert len(pieces) > 1 and all(p.startswith("| k | v |\n| --- | --- |\n| key") for p in pieces)
    assert sum(p.count("| key") for p in pieces) == 40  # every row exactly once
    assert split_table("| a | b |\n| --- | --- |\n| 1 | 2 |", 800) == ["| a | b |\n| --- | --- |\n| 1 | 2 |"]


def _table_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Storage layout of the declarations is shown below.", fontsize=11)
    cells = [["Name", "Type", "Offset"], ["alpha", "integer", "0"], ["beta", "float", "8"], ["gamma", "char", "16"]]
    x0, y0, w, h = 72, 80, 120, 22
    for r in range(len(cells) + 1):
        page.draw_line((x0, y0 + r * h), (x0 + 3 * w, y0 + r * h))
    for c in range(4):
        page.draw_line((x0 + c * w, y0), (x0 + c * w, y0 + len(cells) * h))
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            page.insert_text((x0 + c * w + 6, y0 + r * h + 15), text, fontsize=10)
    page.insert_text((72, 200), "The total size is twenty bytes after alignment.", fontsize=11)
    doc.save(path)
    doc.close()
    return path


def test_ruled_table_is_one_markdown_block_and_not_duplicated_as_prose(tmp_path):
    parsed = parse_pdf(_table_pdf(tmp_path / "t.pdf"), ocr="off")
    page = parsed.pages[0]
    kinds = [b.kind for b in page.blocks]
    assert kinds.count("table") == 1 and page.tables == 1
    table = next(b.text for b in page.blocks if b.kind == "table")
    assert table.splitlines()[0] == "| Name | Type | Offset |" and "| beta | float | 8 |" in table
    prose = " ".join(b.text for b in page.blocks if b.kind != "table")
    assert "beta" not in prose and "Storage layout" in prose and "twenty bytes" in prose
    assert kinds.index("table") > 0 and kinds.index("table") < len(kinds) - 1  # kept in reading order
    chunks, _ = Chunker("structure", min_chunk_chars=10).chunk(parsed, "d", "t.pdf")
    assert any(c.text.startswith("| Name | Type | Offset |") for c in chunks)
    assert parse_pdf(tmp_path / "t.pdf", extract_tables=False, ocr="off").pages[0].tables == 0


def _scanned_pdf(path):
    src = fitz.open()
    page = src.new_page()
    page.insert_text((72, 100), "Syntax directed translation attaches", fontsize=20)
    page.insert_text((72, 140), "semantic rules to grammar productions.", fontsize=20)
    pix = page.get_pixmap(dpi=150)
    out = fitz.open()
    scanned = out.new_page(width=page.rect.width, height=page.rect.height)
    scanned.insert_image(scanned.rect, stream=pix.tobytes("png"))  # an image only: no text layer
    out.save(path)
    return path


def test_scanned_page_is_reported_when_ocr_is_off(tmp_path):
    parsed = parse_pdf(_scanned_pdf(tmp_path / "s.pdf"), ocr="off")
    assert parsed.scanned_pages == [1] and parsed.ocr_pages == [] and parsed.pages[0].text_chars == 0


@pytest.mark.skipif(pdf_parser.ocr_backend("auto") is None, reason="no OCR engine installed (Tesseract or RapidOCR)")
def test_scanned_page_is_read_with_ocr(tmp_path):
    parsed = parse_pdf(_scanned_pdf(tmp_path / "s.pdf"), ocr="auto")
    text = parsed.pages[0].text.lower()
    assert parsed.ocr_pages == [1] and parsed.pages[0].ocr and parsed.ocr_backend in {"tesseract", "rapidocr"}
    assert "syntax directed translation" in text and "productions" in text


async def test_ingestion_warns_about_scanned_pages_it_could_not_read(container, tmp_path, monkeypatch):
    from app.ingestion.pipeline import IngestionError

    monkeypatch.setattr(container.ingestion.s, "ocr_backend", "off")
    with pytest.raises(IngestionError, match="OCR engine"):
        await container.ingestion.ingest(_scanned_pdf(tmp_path / "s.pdf"), "scan.pdf", analyze_images=False)


@pytest.mark.skipif(pdf_parser.ocr_backend("rapidocr") is None, reason="rapidocr_onnxruntime not installed")
def test_rapidocr_backend_reads_a_scanned_page(tmp_path):
    parsed = parse_pdf(_scanned_pdf(tmp_path / "s.pdf"), ocr="rapidocr")
    text = parsed.pages[0].text.lower()
    assert parsed.ocr_backend == "rapidocr" and "translation" in text and "productions" in text


@pytest.mark.skipif(pdf_parser.ocr_backend("auto") is None, reason="no OCR engine installed")
async def test_ingestion_indexes_ocr_text_and_says_so(container, tmp_path):
    report = await container.ingestion.ingest(_scanned_pdf(tmp_path / "s.pdf"), "scan.pdf", analyze_images=False)
    assert report.text_chunks >= 1 and any("with OCR" in w for w in report.warnings)
