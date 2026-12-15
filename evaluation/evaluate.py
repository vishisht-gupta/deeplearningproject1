# End-to-end evaluation of the full RAG pipeline (retrieval + generation + verification).
#
# Usage:
#     python -m evaluation.evaluate --pdf path/to/statistics.pdf
#     python -m evaluation.evaluate --pdf statistics.pdf --suggest-labels     # help label expected_pages
#     python -m evaluation.evaluate --pdf statistics.pdf --judge              # + LLM-judge faithfulness
#     python -m evaluation.evaluate --pdf statistics.pdf --tag baseline       # save as results/baseline.json
#
# Metrics
#   retrieval   Recall@K, Precision@K, MRR (on labelled questions)
#   generation  answer_similarity (embedding cosine to expected answer),
#               citation_coverage, citation_support (deterministic verifier),
#               citation_page_accuracy (cited page ∈ expected_pages),
#               judge_faithfulness (optional LLM judge – treat as a noisy signal)
#   behaviour   refusal accuracy on unanswerable questions, false-refusal rate
#   cost/speed  latency p50/p95/p99, tokens per answer
#
# What changed vs v1's evaluate_rag.py: v1's "faithfulness" was the max cosine
# between the whole answer and any chunk, and its "relevancy" compared the
# answer to a hand-written reference. Neither measured grounding or retrieval.
# Results are also exported in Ragas' column format so you can run Ragas on
# the same outputs (see README).

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import re
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.container import Container
from app.generation.answer_generator import is_refusal
from app.orchestration.graph import initial_state
from evaluation.data import (
    expected_keys,
    is_multi_document,
    load_dataset,
    outcome,
    outcome_counts,
    page_key,
    refusal_by_category,
    scope,
)
from evaluation.metrics import bootstrap_ci, mean, percentiles, precision_at_k, recall_at_k, reciprocal_rank

_DESCRIPTION = (
    "End-to-end evaluation of the full RAG pipeline (retrieval + generation + verification).\n"
    "\n"
    "Usage:\n"
    "    python -m evaluation.evaluate --pdf path/to/statistics.pdf\n"
    "    python -m evaluation.evaluate --pdf statistics.pdf --suggest-labels     # help label expected_pages\n"
    "    python -m evaluation.evaluate --pdf statistics.pdf --judge              # + LLM-judge faithfulness\n"
    "    python -m evaluation.evaluate --pdf statistics.pdf --tag baseline       # save as results/baseline.json\n"
    "\n"
    "Metrics\n"
    "  retrieval   Recall@K, Precision@K, MRR (on labelled questions)\n"
    "  generation  answer_similarity (embedding cosine to expected answer),\n"
    "              citation_coverage, citation_support (deterministic verifier),\n"
    "              citation_page_accuracy (cited page \u2208 expected_pages),\n"
    "              judge_faithfulness (optional LLM judge \u2013 treat as a noisy signal)\n"
    "  behaviour   refusal accuracy on unanswerable questions, false-refusal rate\n"
    "  cost/speed  latency p50/p95/p99, tokens per answer\n"
    "\n"
    "What changed vs v1's evaluate_rag.py: v1's \"faithfulness\" was the max cosine\n"
    "between the whole answer and any chunk, and its \"relevancy\" compared the\n"
    "answer to a hand-written reference. Neither measured grounding or retrieval.\n"
    "Results are also exported in Ragas' column format so you can run Ragas on\n"
    "the same outputs (see README).\n"
)


ROOT = Path(__file__).resolve().parent

JUDGE_PROMPT = (
    "You are grading whether an answer is faithful to the given context.\n"
    "Split the answer into atomic factual claims. For each claim decide if the context supports it.\n"
    "Return JSON only: {{\"claims\": [{{\"claim\": \"...\", \"supported\": true}}]}}\n"
    "\n"
    "Context:\n"
    "{context}\n"
    "\n"
    "Answer:\n"
    "{answer}"
)


async def judge_faithfulness(
    container: Container, answer: str, contexts: list[str], judge_model: str | None = None
) -> float | None:
    # LLM-judge faithfulness. Pass a judge_model different from the generator:
    # a model grading its own answers tends to be lenient (self-preference bias).
    if not container.llm.configured or is_refusal(answer):
        return None
    prompt = JUDGE_PROMPT.format(context="\n---\n".join(contexts)[:12000], answer=answer)
    try:
        response = await container.llm.complete(
            [{"role": "user", "content": prompt}], temperature=0.0, model=judge_model or container.llm.model
        )
        payload = json.loads(re.search(r"\{.*\}", response.text, re.S).group(0))
        claims = payload.get("claims", [])
        return sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else None
    except Exception as exc:  # report once instead of silently returning None for every question
        if not _JUDGE_ERRORS:
            print(
                f"judge failed ({type(exc).__name__}: {str(exc)[:300]}); judge_faithfulness will be null. "
                "Check that --judge-model is a model your Groq account can use.",
                file=sys.stderr,
            )
        _JUDGE_ERRORS.append(type(exc).__name__)
        return None


_JUDGE_ERRORS: list[str] = []


def cosine(container: Container, a: str, b: str) -> float | None:
    if not a or not b:
        return None
    vectors = container.embedder.embed_documents([a, b])
    return float(np.dot(vectors[0], vectors[1]))


async def run(args) -> dict:
    if getattr(args, "fresh", False):
        # parse and index again in a throw-away store, so parser/chunker changes are what gets measured
        with tempfile.TemporaryDirectory() as tmp:
            return await _run(args, {"data_dir": Path(tmp), "vector_backend": "local"})
    return await _run(args, {})


async def _run(args, overrides: dict) -> dict:
    settings = get_settings().model_copy(update={"cache_enabled": False, **overrides})
    container = await Container.create(settings)
    name_to_id = {}
    for pdf in map(Path, args.pdf):
        report = await container.ingestion.ingest(pdf, pdf.name, analyze_images=args.images)
        if report.already_ingested:
            print(f"{pdf.name}: using the copy indexed earlier (parsed by the code of that time). "
                  "Pass --fresh to parse and index it again with the current code.")
        name_to_id[pdf.name] = report.document_id
    # --only: a subset (e.g. the unanswerable questions) without a full run's tokens; --split: dev or test
    dataset = load_dataset(args.dataset, args.only, args.split)
    multi = is_multi_document(dataset)
    k = args.k

    if args.suggest_labels:
        for item in dataset:
            plan = container.router.plan(item["question"])
            result = await asyncio.to_thread(container.retriever.retrieve, plan, scope(item, name_to_id))
            pages = [page_key(c.chunk.document_name, c.chunk.page, multi) for c in result.contexts]
            print(f"{item['id']}  {item['question'][:60]:<60}  pages={pages}  top_score={result.top_score}")
        await container.aclose()
        return {}

    rows = []
    for item in dataset:
        start = time.perf_counter()
        state = await container.pipeline.run(initial_state(item["question"], document_ids=scope(item, name_to_id)))
        latency = (time.perf_counter() - start) * 1000
        contexts = state.get("contexts") or []
        ids = [c.chunk.chunk_id for c in contexts]
        pages = [page_key(c.chunk.document_name, c.chunk.page, multi) for c in contexts]
        cand = state["retrieval"].candidates if state.get("retrieval") else []
        cand_ids = [c.chunk.chunk_id for c in cand]
        cand_pages = [page_key(c.chunk.document_name, c.chunk.page, multi) for c in cand]
        rel_ids, rel_pages = set(item.get("relevant_chunk_ids") or []), expected_keys(item, multi)
        labelled = item["answerable"] and (rel_ids or rel_pages)
        answer = state["answer"]
        refused = state["status"] == "no_answer"
        report_v = state.get("report")
        citations = state.get("citations") or []
        row = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "answer": answer,
            "status": state["status"],
            "error": state.get("error"),  # why the LLM failed, for degraded answers
            "model": state.get("model_used"),  # differs from LLM_MODEL when a fallback model answered
            "query_type": state["plan"].query_type.value,
            "retrieved_pages": pages,
            "latency_ms": round(latency, 1),
            "tokens": state["usage"].total_tokens,
            "trace": state["trace"],
            "recall_at_k": recall_at_k(ids, pages, rel_ids, rel_pages, k) if labelled else None,
            "precision_at_k": precision_at_k(ids, pages, rel_ids, rel_pages, k) if labelled else None,
            "mrr": reciprocal_rank(ids, pages, rel_ids, rel_pages) if labelled else None,
            "candidate_recall": recall_at_k(cand_ids, cand_pages, rel_ids, rel_pages, len(cand_ids)) if labelled else None,
            "answer_similarity": cosine(container, answer, item.get("expected_answer", "")) if not refused else None,
            "citation_coverage": report_v.coverage if report_v and not report_v.is_refusal else None,
            "citation_support": report_v.supported_ratio if report_v and not report_v.is_refusal else None,
            "citation_page_accuracy": (
                sum(page_key(c["document_name"], c["page"], multi) in rel_pages for c in citations) / len(citations)
                if citations and rel_pages
                else None
            ),
            "refused": refused,
            "answerable": item["answerable"],
            # judge only answers the LLM wrote (not refusals or the degraded passage fallback)
            "judge_faithfulness": await judge_faithfulness(container, answer, [c.text for c in contexts], args.judge_model)
            if args.judge and state["status"] in ("answered", "answered_with_warnings")
            else None,
            "ragas": {
                "user_input": item["question"],
                "response": answer,
                "retrieved_contexts": [c.text for c in contexts],
                "reference": item.get("expected_answer", ""),
            },
        }
        row["outcome"] = outcome(row)
        rows.append(row)
        print(
            f"[{item['id']}] {row['status']:<22} R@{k}={row['recall_at_k']}  MRR={row['mrr']}  "
            f"cov={row['citation_coverage']}  sup={row['citation_support']}  {row['latency_ms']:.0f}ms"
        )
        await asyncio.sleep(args.delay)

    unanswerable = [r for r in rows if not r["answerable"]]
    answerable = [r for r in rows if r["answerable"]]
    summary = {
        "config": {
            "chunk_strategy": settings.chunk_strategy,
            "chunk_size": settings.chunk_size,
            "retrieval_mode": settings.retrieval_mode,
            "fusion_mode": settings.fusion_mode,
            "rerank_enabled": settings.rerank_enabled,
            "llm_model": settings.llm_model,
            "judge_model": (args.judge_model or settings.llm_model) if args.judge else None,
            "prompt_version": settings.prompt_version,
            "k": k,
            "split": args.split,
            "documents": list(name_to_id),
            "pdf_extract_tables": settings.pdf_extract_tables,
            "llm_max_tokens": settings.llm_max_tokens,
            "fresh_index": bool(overrides),
        },
        "labelled_questions": sum(r["recall_at_k"] is not None for r in rows),
        "questions": len(rows),
        f"recall_at_{k}": mean([r["recall_at_k"] for r in rows]),
        f"recall_at_{k}_ci95": bootstrap_ci([r["recall_at_k"] for r in rows]),
        f"precision_at_{k}": mean([r["precision_at_k"] for r in rows]),
        "mrr": mean([r["mrr"] for r in rows]),
        "mrr_ci95": bootstrap_ci([r["mrr"] for r in rows]),
        "candidate_recall": mean([r["candidate_recall"] for r in rows]),
        "answer_similarity": mean([r["answer_similarity"] for r in rows]),
        "citation_coverage": mean([r["citation_coverage"] for r in rows]),
        "citation_support": mean([r["citation_support"] for r in rows]),
        "citation_support_ci95": bootstrap_ci([r["citation_support"] for r in rows]),
        "citation_page_accuracy": mean([r["citation_page_accuracy"] for r in rows]),
        "judge_faithfulness": mean([r["judge_faithfulness"] for r in rows]),
        "judge_faithfulness_ci95": bootstrap_ci([r["judge_faithfulness"] for r in rows]),
        "refusal_accuracy": mean([float(r["refused"]) for r in unanswerable]),
        "false_refusal_rate": mean([float(r["refused"]) for r in answerable]),
        "verified_answer_rate": mean([float(r["status"] == "answered") for r in answerable]),
        # LLM failures make refusal and answer metrics unreliable: rerun if this is not 0
        "degraded_answers": sum(r["status"] == "degraded" for r in rows),
        # answers written by a fallback model: report results per model if this is not 0
        "fallback_answers": sum(1 for r in rows if r.get("model") and r["model"] != get_settings().llm_model),
        "latency_ms": percentiles([r["latency_ms"] for r in rows]),
        "tokens_per_answer": mean([r["tokens"] for r in rows]),
        # where each question ended up: retrieval miss, reranker drop, refusal, verification failure ...
        "outcomes": outcome_counts(rows),
        "refusal_by_category": refusal_by_category(rows),
    }
    print("\n" + json.dumps(summary, indent=2))
    out = Path(args.out) if args.out else ROOT / "results" / f"{args.tag or time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str))
    ragas_path = out.with_suffix(".ragas.jsonl")
    ragas_path.write_text("".join(json.dumps(r["ragas"]) + "\n" for r in rows))
    print(f"\nSaved {out} and {ragas_path}")
    await container.aclose()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", required=True, nargs="+", help="one or more PDFs (see evaluation/data.py)")
    parser.add_argument("--split", choices=["dev", "test"], help="evaluate only this part of the dataset")
    parser.add_argument("--dataset", default=str(ROOT / "dataset.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out")
    parser.add_argument("--tag", help="name for the results file, e.g. baseline")
    parser.add_argument("--fresh", action="store_true",
                        help="re-parse and re-index the PDFs in a temporary local store (measures the current parser)")
    parser.add_argument("--judge", action="store_true", help="add LLM-judge faithfulness (extra LLM calls)")
    parser.add_argument(
        "--judge-model",
        help="model for the judge; use one different from LLM_MODEL to avoid self-grading bias "
        "(e.g. llama-3.3-70b-versatile when answers come from openai/gpt-oss-120b)",
    )
    parser.add_argument("--images", action="store_true", help="also run vision analysis during ingestion")
    parser.add_argument("--suggest-labels", action="store_true")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between questions (provider rate limits)")
    parser.add_argument("--only", help="comma-separated question ids to run, e.g. q44,q45,q46")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
