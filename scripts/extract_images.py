# Render the visual pages of a PDF to JPEG (replaces v1's test_extractor.py).
#
# python -m scripts.extract_images paper.pdf --out extracted_images --mode auto

from __future__ import annotations

import argparse
from pathlib import Path

from app.ingestion.image_extractor import render_page_jpeg, select_visual_pages
from app.ingestion.pdf_parser import parse_pdf

_DESCRIPTION = (
    "Render the visual pages of a PDF to JPEG (replaces v1's test_extractor.py).\n"
    "\n"
    "python -m scripts.extract_images paper.pdf --out extracted_images --mode auto\n"
)



def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument("pdf")
    parser.add_argument("--out", default="extracted_images")
    parser.add_argument("--mode", choices=["auto", "all"], default="auto")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    document = parse_pdf(args.pdf)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for page in select_visual_pages(document, args.mode, max_pages=10_000):
        data = render_page_jpeg(args.pdf, page, dpi=args.dpi)
        (out / f"page{page}.jpg").write_bytes(data)
        info = document.pages[page - 1]
        print(f"page {page}: images={info.has_images} drawings={info.drawing_count} chars={info.text_chars} -> {len(data) // 1024} KB")


if __name__ == "__main__":
    main()
