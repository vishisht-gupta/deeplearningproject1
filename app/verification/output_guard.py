from __future__ import annotations

import re
from typing import Sequence

from app.retrieval.types import ContextItem

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML = re.compile(r"<\s*(?:img|script|iframe|object|embed)\b[^>]*>(?:.*?<\s*/\s*(?:script|iframe|object)\s*>)?", re.I | re.S)
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_URL = re.compile(r"\b(?:https?|ftp)://[^\s)\]>\"']+|\bwww\.[^\s)\]>\"']+", re.I)


def guard_output(answer: str, contexts: Sequence[ContextItem]) -> tuple[str, list[str]]:
    source_text = "\n".join(c.text for c in contexts)
    removed: list[str] = []

    def drop(match: re.Match) -> str:
        removed.append(match.group(0)[:120])
        return ""

    text = _IMAGE.sub(drop, answer)
    text = _HTML.sub(drop, text)

    def link(match: re.Match) -> str:
        label, url = match.group(1), match.group(2)
        if url in source_text:
            return match.group(0)
        removed.append(url[:120])
        return label

    text = _LINK.sub(link, text)

    def bare(match: re.Match) -> str:
        url = match.group(0).rstrip(".,;:")
        if url in source_text:
            return match.group(0)
        removed.append(url[:120])
        return "[link removed]"

    text = _URL.sub(bare, text)
    return text, removed
