# Shared dataset handling for evaluate.py, experiments.py and ablation.py.
#
# Dataset items (evaluation/dataset.json -> "items"):
#
#     id, question, expected_answer, answerable, category,
#     expected_pages   pages that contain the answer
#     document         optional: file name of the PDF the question is about
#     split            optional: "dev" (tune thresholds, prompts, chunking) or "test" (report once)
#
# Several PDFs: pass them all with --pdf a.pdf b.pdf. Questions with a
# ``document`` are answered from that document only; questions without one
# search every document (cross-document questions). Page labels then become
# "<file name>#<page>", so page 3 of one PDF never counts as page 3 of another.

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
    # Document ids a question may be answered from.
    name = item.get("document")
    if not name:
        return list(name_to_id.values())
    if name not in name_to_id:
        raise SystemExit(f"{item['id']}: document {name!r} was not passed with --pdf ({', '.join(name_to_id)})")
    return [name_to_id[name]]


def outcome(row: dict) -> str:
    # Where an answer went wrong (or right), from the signals evaluate.py records.
    #
    # Retrieval misses are judged at page level: "candidates" = the reranker's
    # input, "top-k" = what the LLM saw. A verified answer is not necessarily a
    # correct one: grade correctness separately (ablation.py / judge_agreement.py).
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
