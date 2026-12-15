from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def load_dataset(path: str | Path, only: str | None = None, split: str | None = None) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    if only:
        wanted = {q.strip() for q in only.split(",") if q.strip()}
        items = [i for i in items if i["id"] in wanted]
    if split:
        items = [i for i in items if i.get("split") == split]
    return items


def is_multi_document(items: list[dict]) -> bool:
    return any(i.get("document") for i in items)


def page_key(document_name: str, page: int, multi: bool):
    return f"{document_name}#{page}" if multi else page


def expected_keys(item: dict, multi: bool) -> set:
    pages = item.get("expected_pages") or []
    if not multi:
        return set(pages)
    if not item.get("document"):
        return set(pages)  # already written as "<file>#<page>" for cross-document questions
    return {page_key(item["document"], p, True) if isinstance(p, int) else p for p in pages}


def scope(item: dict, name_to_id: dict[str, str]) -> list[str]:
    name = item.get("document")
    if not name:
        return list(name_to_id.values())
    if name not in name_to_id:
        raise SystemExit(f"{item['id']}: document {name!r} was not passed with --pdf ({', '.join(name_to_id)})")
    return [name_to_id[name]]


def outcome(row: dict) -> str:
    if row["status"] == "degraded":
        return "llm_unavailable"
    if not row["answerable"]:
        return "correct_refusal" if row["refused"] else "answered_unanswerable"
    labelled = row.get("recall_at_k") is not None
    missed_candidates = labelled and not row.get("candidate_recall")
    dropped_by_rerank = labelled and not missed_candidates and not row.get("recall_at_k")
    if row["refused"]:
        if missed_candidates:
            return "refused_retrieval_miss"
        if dropped_by_rerank:
            return "refused_dropped_by_reranker"
        return "refused_despite_evidence"
    if missed_candidates:
        return "answered_retrieval_miss"
    if dropped_by_rerank:
        return "answered_dropped_by_reranker"
    if row["status"] == "answered_with_warnings":
        return "answered_failed_verification"
    return "answered_verified"


def outcome_counts(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(outcome(r) for r in rows).most_common())


def refusal_by_category(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for category in sorted({r["category"] for r in rows if not r["answerable"]}):
        mine = [r for r in rows if not r["answerable"] and r["category"] == category]
        out[category] = {"questions": len(mine), "refused": sum(r["refused"] for r in mine)}
    return out
