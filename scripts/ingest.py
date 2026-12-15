# Ingest one or more PDFs from the command line (no server needed).
#
# python -m scripts.ingest docs/*.pdf --no-images
# python -m scripts.ingest paper.pdf --force

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from app.config import get_settings
from app.container import Container
from app.observability.logger import setup_logging


async def main_async(args) -> None:
    settings = get_settings()
    setup_logging(settings.log_level, json_logs=False)
    container = await Container.create(settings)
    try:
        for pdf in args.pdfs:
            path = Path(pdf)
            report = await container.ingestion.ingest(path, path.name, analyze_images=not args.no_images, force=args.force)
            print(json.dumps(asdict(report), indent=2))
    finally:
        await container.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into DocuMind")
    parser.add_argument("pdfs", nargs="+")
    parser.add_argument("--no-images", action="store_true", help="skip vision analysis of visual pages")
    parser.add_argument("--force", action="store_true", help="re-ingest even if already ingested")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
