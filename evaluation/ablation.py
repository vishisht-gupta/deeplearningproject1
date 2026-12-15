# End-to-end ablation: retrieval setups against a long-context baseline.
#
# Answers "does retrieval beat putting the whole document in the prompt, and at
# what latency and cost?". Every setup answers the same questions with the same
# LLM; only how the context is chosen changes:
#
#     bm25           BM25 only, no reranker
#     dense          dense (BGE) only, no reranker
#     hybrid         BM25 + dense with reciprocal rank fusion, no reranker
#     hybrid_rerank  the default pipeline (RRF + cross-encoder + verification loop)
#     long_context   no retrieval: every chunk of the document is a numbered source
#
# Reported per setup: answer correctness (LLM judge against the reference answer,
# with a 95% bootstrap interval), refusal accuracy, false refusals, cited-page
# accuracy, Recall@5 (retrieval setups), latency p50/p95, prompt and completion
# tokens, and cost per query when you give prices.
#
# LLM budget. Free API tiers run out fast (a long-context prompt for a 60-page
# PDF is ~20-30k tokens per question). So:
#
# * ``--dry-run`` estimates prompt tokens per setup without calling the LLM,
# * ``--sample N`` runs a fixed, stratified subset of the questions,
# * results are appended to a JSONL file as they arrive and a rerun skips the
#   questions already done, so a run cut short by a rate limit can be resumed.
#
#     python -m evaluation.ablation --pdf X.pdf --dry-run
#     python -m evaluation.ablation --pdf X.pdf --sample 20 --judge-model qwen/qwen3.8-27b \
#         --price-in 0.15 --price-out 0.60 --delay 5
#
# Prices are USD per million tokens; copy them from your provider's pricing page.

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.container import Container
from app.generation.answer_generator import is_refusal
from app.infrastructure.errors import describe_error, retry_hint
from app.memory.store import InMemoryKeyValueStore
from app.orchestration.graph import initial_state
from app.retrieval.types import ContextItem
from app.retrieval.vector_store import LocalVectorStore
from app.verification.citation_checker import citation_ids, normalize_citations
from evaluation.data import expected_keys, is_multi_document, load_dataset, page_key, scope
from evaluation.metrics import bootstrap_ci, mean, percentiles, recall_at_k

ROOT = Path(__file__).resolve().parent

SETUPS: dict[str, dict | None] = {
    "bm25": {"retrieval_mode": "bm25", "rerank_enabled": False},
    "dense": {"retrieval_mode": "dense", "rerank_enabled": False},
    "hybrid": {"rerank_enabled": False},
    "hybrid_rerank": {},
    "long_context": None,  # whole document in the prompt
}

CORRECTNESS_PROMPT = (
    "You grade an answer to a question about a document against a reference answer.\n"
    "Return JSON only, no other text: {{\"verdict\": \"correct\" | \"partial\" | \"wrong\", \"reason\": \"<one sentence>\"}}\n"
    "- correct: states the reference's key facts and nothing that contradicts them (wording may differ)\n"
    "- partial: some key facts right, but others missing or wrong\n"
    "- wrong: the key facts are missing or wrong, or it refuses to answer\n"
    "\n"
    "Question: {question}\n"
    "\n"
    "Reference answer: {reference}\n"
    "\n"
    "Answer to grade:\n"
    "{answer}"
)

VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


def approx_tokens(text: str) -> int:
    # ~4 characters per token for English text; good enough for budgeting.
    return max(1, round(len(text) / 4))


def messages_tokens(messages: list[dict]) -> int:
    return sum(approx_tokens(m["content"]) for m in messages if isinstance(m.get("content"), str))


def parse_json_object(text: str) -> dict | None:
    # Last top-level JSON object in a model reply, ignoring <think> blocks and code fences.
    #
    # Decodes from each "{" with a real JSON decoder, so braces inside strings
    # (a reason quoting "{ action }") do not break it.
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    decoder = json.JSONDecoder()
    found, pos = None, text.find("{")
    while pos != -1:
        try:
            obj, length = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        pos = text.find("{", pos + length)
    return found


def stratified_sample(items: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    # Fixed subset that keeps the share of unanswerable questions (at least one if any exist).
    if not n or n >= len(items):
        return items
    answerable = [i for i in items if i["answerable"]]
    unanswerable = [i for i in items if not i["answerable"]]
    rng = random.Random(seed)
    k_un = min(len(unanswerable), max(1 if unanswerable else 0, round(n * len(unanswerable) / len(items))))
    chosen = rng.sample(unanswerable, k_un) + rng.sample(answerable, min(len(answerable), n - k_un))
    return sorted(chosen, key=lambda i: i["id"])


def cost_usd(prompt_tokens: int, completion_tokens: int, price_in: float | None, price_out: float | None):
    if price_in is None or price_out is None:
        return None
    return round((prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000, 6)


def long_context_sources(container: Container, document_ids: list[str]) -> list[ContextItem]:
    chunks = sorted(container.documents.all_chunks(document_ids), key=lambda c: (c.document_name, c.page, c.chunk_index))
    return [ContextItem(source_id=f"S{i}", chunk=c, text=c.text, score=None) for i, c in enumerate(chunks, 1)]


@dataclass
class Prepared:
    setup: str
    container: Container
    name_to_id: dict[str, str]

    @property
    def document_id(self) -> str:  # single-document convenience
        return next(iter(self.name_to_id.values()))


async def prepare(setup: str, pdf: Path | list[Path], tmp: Path, embedder, reranker, chat_provider=None) -> Prepared:
    overrides = SETUPS[setup] or {}
    settings = get_settings().model_copy(
        update={"data_dir": tmp / setup, "vector_backend": "local", "cache_enabled": False, **overrides}
    )
    container = await Container.create(
        settings,
        embedder=embedder,
        reranker=reranker if settings.rerank_enabled else None,
        vector_store=LocalVectorStore(tmp / setup / "vectors"),
        kv=InMemoryKeyValueStore(),
        chat_provider=chat_provider,  # tests inject a fake; None = the configured provider
    )
    name_to_id = {}
    for path in pdf if isinstance(pdf, list) else [pdf]:
        report = await container.ingestion.ingest(path, path.name, analyze_images=False)
        name_to_id[path.name] = report.document_id
    return Prepared(setup, container, name_to_id)


def estimate(p: Prepared, item: dict) -> int:
    # Prompt tokens this setup would send for one question, without calling the LLM.
    nodes = p.container.pipeline.nodes
    ids = scope(item, p.name_to_id)
    if p.setup == "long_context":
        contexts = long_context_sources(p.container, ids)
    else:
        contexts = p.container.retriever.retrieve(p.container.router.plan(item["question"]), ids).contexts
    return messages_tokens(nodes.generator.messages(item["question"], contexts))


async def answer(p: Prepared, item: dict, multi: bool = False) -> dict:
    # One question through one setup. Never raises: failures become status 'error'.
    nodes = p.container.pipeline.nodes
    ids = scope(item, p.name_to_id)
    start = time.perf_counter()
    if p.setup == "long_context":
        contexts = long_context_sources(p.container, ids)
        try:
            response = await p.container.llm.complete(nodes.generator.messages(item["question"], contexts))
        except Exception as exc:  # rate limit, request too large, outage
            return {"status": "error", "error": type(exc).__name__, "error_detail": describe_error(exc),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1)}
        text = normalize_citations(response.text)
        status = "no_answer" if is_refusal(text) else "answered"
        usage, model_name = response.usage, response.model
        retrieved_pages: list[int] = []
    else:
        state = await p.container.pipeline.run(initial_state(item["question"], document_ids=ids))
        contexts = state.get("contexts") or []
        text, status, usage = state["answer"], state["status"], state["usage"]
        model_name = state.get("model_used")
        retrieved_pages = [page_key(c.chunk.document_name, c.chunk.page, multi) for c in contexts]
        if status == "degraded":
            return {"status": "error", "error": state.get("error") or "degraded",
                    "error_detail": state.get("error_detail"),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1)}
    by_id = {c.source_id: c for c in contexts}
    cited_pages = sorted({page_key(by_id[s].chunk.document_name, by_id[s].chunk.page, multi)
                          for s in citation_ids(text) if s in by_id})
    return {
        "status": status,
        "answer": text,
        "model": model_name,  # a fallback model may have answered: compare setups per model
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "retrieved_pages": retrieved_pages,
        "cited_pages": cited_pages,
    }


async def grade(container: Container, item: dict, text: str, judge_model: str | None) -> tuple[str | None, str | None]:
    # Correctness verdict against the reference answer (answerable questions only).
    if not judge_model or not item["answerable"]:
        return None, None
    if is_refusal(text):
        return "wrong", "refused an answerable question"
    prompt = CORRECTNESS_PROMPT.format(question=item["question"], reference=item.get("expected_answer", ""), answer=text)
    try:
        response = await container.llm.complete([{"role": "user", "content": prompt}], temperature=0.0, model=judge_model)
    except Exception as exc:
        return None, f"judge failed: {type(exc).__name__}: {describe_error(exc)}"
    payload = parse_json_object(response.text) or {}
    verdict = str(payload.get("verdict", "")).lower()
    if verdict not in VERDICT_SCORE:  # malformed JSON: fall back to the verdict field alone
        match = re.search(r'"verdict"\s*:\s*"(correct|partial|wrong)"', response.text or "", re.I)
        verdict = match.group(1).lower() if match else verdict
    return (verdict if verdict in VERDICT_SCORE else None), payload.get("reason")


def row_key(row: dict) -> tuple:
    return row["setup"], row["id"], row.get("trial", 0)  # rows written before --trials existed are trial 0


def success(row: dict) -> bool | None:
    # Right outcome for one run: fully correct answer, or a refusal of an unanswerable question. None = not gradable.
    if row["status"] == "error":
        return None
    if not row["answerable"]:
        return row["status"] == "no_answer"
    return None if row.get("verdict") not in VERDICT_SCORE else row["verdict"] == "correct"


def consistency(rows: list[dict]) -> dict | None:
    # pass@1 and pass^n over questions that have all n trials graded (n = most trials any question has).
    by_question: dict[str, list[bool]] = {}
    for row in rows:
        by_question.setdefault(row["id"], []).append(success(row))
    n = max((len(v) for v in by_question.values()), default=0)
    if n < 2:
        return None
    complete = [v for v in by_question.values() if len(v) == n and None not in v]
    if not complete:
        return None
    decisions = {}
    for row in rows:
        if row["status"] != "error":
            decisions.setdefault(row["id"], set()).add(row["status"] == "no_answer")
    return {
        "trials": n,
        "questions": len(complete),
        "pass@1": round(sum(sum(v) / n for v in complete) / len(complete), 4),
        "pass^k": round(sum(all(v) for v in complete) / len(complete), 4),
        "pass^k_ci95": bootstrap_ci([float(all(v)) for v in complete]),
        # answer-or-refuse decided the same way in every run
        "same_decision_rate": round(sum(len(d) == 1 for d in decisions.values()) / len(decisions), 4),
    }


def summarize(rows: list[dict], k: int = 5, price_in: float | None = None, price_out: float | None = None) -> list[dict]:
    out = []
    for setup in dict.fromkeys(r["setup"] for r in rows):
        mine = [r for r in rows if r["setup"] == setup]
        ok = [r for r in mine if r["status"] != "error"]
        answerable = [r for r in ok if r["answerable"]]
        unanswerable = [r for r in ok if not r["answerable"]]
        scores = [VERDICT_SCORE[r["verdict"]] for r in answerable if r.get("verdict") in VERDICT_SCORE]
        recalls = [
            recall_at_k([], r["retrieved_pages"][:k], set(), set(r["expected_pages"]), k)
            for r in answerable
            if r["expected_pages"] and r["retrieved_pages"]
        ]
        page_hits = [float(bool(set(r["cited_pages"]) & set(r["expected_pages"]))) for r in answerable
                     if r["expected_pages"] and r["status"] != "no_answer"]
        prompt = [r["prompt_tokens"] for r in ok]
        completion = [r["completion_tokens"] for r in ok]
        costs = [cost_usd(r["prompt_tokens"], r["completion_tokens"], price_in, price_out) for r in ok]
        out.append({
            "setup": setup,
            "questions": len(mine),
            "errors": len(mine) - len(ok),
            "correctness": mean(scores),
            "correctness_ci95": bootstrap_ci(scores),
            "fully_correct": sum(s == 1.0 for s in scores),
            "graded": len(scores),
            "refusal_accuracy": mean([float(r["status"] == "no_answer") for r in unanswerable]),
            "false_refusal_rate": mean([float(r["status"] == "no_answer") for r in answerable]),
            "cited_page_accuracy": mean(page_hits),
            f"recall@{k}": mean(recalls) if recalls else None,
            "latency_ms": percentiles([r["latency_ms"] for r in ok]),
            "prompt_tokens_mean": round(sum(prompt) / len(prompt)) if prompt else None,
            "completion_tokens_mean": round(sum(completion) / len(completion)) if completion else None,
            "cost_per_query_usd": round(sum(costs) / len(costs), 6) if costs and None not in costs else None,
            "consistency": consistency(mine),
        })
    return out


def markdown_table(summary: list[dict], k: int = 5) -> str:
    def fmt(v, digits=2):
        return "–" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))

    def ci(pair):
        return "" if not pair else f" ({pair[0]:.2f}–{pair[1]:.2f})"

    lines = [
        f"| setup | runs | errors | correctness (95% CI) | fully correct | refusal acc. | false refusals | "
        f"cited page acc. | Recall@{k} | p50 s | p95 s | prompt tok | completion tok | cost/query USD |",
        "|" + "---|" * 14,
    ]
    for s in summary:
        lat = s["latency_ms"]
        lines.append(
            f"| {s['setup']} | {s['questions']} | {s['errors']} | {fmt(s['correctness'])}{ci(s['correctness_ci95'])} | "
            f"{s['fully_correct']}/{s['graded']} | {fmt(s['refusal_accuracy'])} | {fmt(s['false_refusal_rate'])} | "
            f"{fmt(s['cited_page_accuracy'])} | {fmt(s[f'recall@{k}'])} | "
            f"{fmt(lat['p50'] / 1000 if lat.get('p50') is not None else None, 1)} | "
            f"{fmt(lat['p95'] / 1000 if lat.get('p95') is not None else None, 1)} | {fmt(s['prompt_tokens_mean'])} | "
            f"{fmt(s['completion_tokens_mean'])} | {fmt(s['cost_per_query_usd'], 5)} |"
        )
    runs = [s for s in summary if s.get("consistency")]
    if runs:
        lines += ["", "Consistency over repeated runs (a question passes only if every run is right):", "",
                  "| setup | runs per question | questions | pass@1 | pass^k (95% CI) | same answer/refuse decision |",
                  "|---|---|---|---|---|---|"]
        for s in runs:
            c = s["consistency"]
            lines.append(f"| {s['setup']} | {c['trials']} | {c['questions']} | {c['pass@1']:.2f} | "
                         f"{c['pass^k']:.2f}{ci(c['pass^k_ci95'])} | {c['same_decision_rate']:.2f} |")
    return "\n".join(lines)


def judge_failed(row: dict) -> bool:
    return str(row.get("verdict_reason") or "").startswith("judge failed")


def stop_message(count: int, row: dict) -> bool:
    detail = row.get("error_detail") or row.get("verdict_reason") or ""
    wait = retry_hint(detail)
    print(f"\nStopping: {count} failures in a row ({row.get('error') or 'judge'}: {detail}).\n"
          + (f"The provider says to try again in {wait}.\n" if wait else "")
          + "Finished questions are saved. Run the same command later (e.g. after the provider's limit resets) "
          "to resume: answered questions are skipped and missing verdicts are graded again.")
    return True


def load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def main_async(args) -> None:
    from app.retrieval.embeddings import SentenceTransformerEmbedder
    from app.retrieval.reranker import CrossEncoderReranker

    pdfs = [Path(p) for p in args.pdf]
    dataset = stratified_sample(load_dataset(args.dataset, args.only, args.split), args.sample, args.seed)
    multi = is_multi_document(dataset)
    setups = args.setups or list(SETUPS)
    base = get_settings()
    embedder = SentenceTransformerEmbedder(base.embedding_model, base.model_device, base.embedding_batch_size,
                                           base.embedding_query_instruction)
    reranker = CrossEncoderReranker(base.reranker_model, base.model_device)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = Path(args.out) if args.out else out_dir / f"ablation-{args.tag}.jsonl"
    latest_rows = {row_key(r): r for r in load_done(out)}  # resume: latest attempt per question and trial
    consecutive_errors, stopped = 0, False

    with tempfile.TemporaryDirectory() as tmp:
        for setup in setups:
            if stopped:
                break
            prepared = await prepare(setup, pdfs, Path(tmp), embedder, reranker)
            if args.dry_run:
                tokens = [estimate(prepared, item) for item in dataset]
                print(f"{setup:14s} ~{round(sum(tokens) / len(tokens)):>7,} prompt tokens per question, "
                      f"~{sum(tokens):>10,} for {len(tokens)} questions (max {max(tokens):,})")
                await prepared.container.aclose()
                continue
            for item, trial in ((i, t) for i in dataset for t in range(args.trials)):
                label = item["id"] if args.trials == 1 else f"{item['id']}#{trial + 1}"
                previous = latest_rows.get((setup, item["id"], trial))
                if previous and previous["status"] != "error":
                    if args.judge_model and not args.dry_run and item["answerable"] and not previous.get("verdict"):
                        # answered earlier but the judge failed: grade again, keep the answer
                        previous["verdict"], previous["verdict_reason"] = await grade(
                            prepared.container, item, previous.get("answer", ""), args.judge_model)
                        with out.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(previous, ensure_ascii=False) + "\n")
                        print(f"[{setup:13s} {label}] regraded: {previous.get('verdict') or previous.get('verdict_reason')}")
                        consecutive_errors = consecutive_errors + 1 if judge_failed(previous) else 0
                        if consecutive_errors >= args.max_consecutive_errors:
                            stopped = stop_message(consecutive_errors, previous)
                            break
                        await asyncio.sleep(args.delay)
                    continue
                row = {"setup": setup, "id": item["id"], "trial": trial, "category": item["category"],
                       "answerable": item["answerable"],
                       "expected_pages": sorted(expected_keys(item, multi)), "prompt_tokens": 0, "completion_tokens": 0,
                       "retrieved_pages": [], "cited_pages": [], **await answer(prepared, item, multi)}
                if row["status"] != "error":
                    row["verdict"], row["verdict_reason"] = await grade(prepared.container, item, row["answer"], args.judge_model)
                print(f"[{setup:13s} {label}] {row['status']:10s} {row.get('verdict') or '':8s} "
                      f"{row['latency_ms'] / 1000:5.1f}s {row['prompt_tokens']:>6} tok {row.get('error') or ''}")
                with out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                consecutive_errors = consecutive_errors + 1 if row["status"] == "error" or judge_failed(row) else 0
                if consecutive_errors >= args.max_consecutive_errors:
                    stopped = stop_message(consecutive_errors, row)
                    break
                await asyncio.sleep(args.delay)
            await prepared.container.aclose()

    if args.dry_run:
        return
    rows = [r for r in load_done(out) if r["setup"] in setups and r["id"] in {i["id"] for i in dataset}]
    latest = {row_key(r): r for r in rows}  # a resumed question keeps its latest attempt
    summary = summarize(list(latest.values()), price_in=args.price_in, price_out=args.price_out)
    table = markdown_table(summary)
    print("\n" + table)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved {out}, {out.with_suffix('.summary.json')} and {out.with_suffix('.md')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end ablation incl. a long-context baseline")
    parser.add_argument("--pdf", required=True, nargs="+", help="one or more PDFs (see evaluation/data.py)")
    parser.add_argument("--dataset", default=str(ROOT / "dataset.json"))
    parser.add_argument("--split", choices=["dev", "test"], help="use only this part of the dataset")
    parser.add_argument("--setups", nargs="*", choices=list(SETUPS), help="default: all")
    parser.add_argument("--sample", type=int, help="run a fixed stratified subset of N questions")
    parser.add_argument("--trials", type=int, default=1,
                        help="answer every question N times and report consistency (pass^N: right in all N runs)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", help="comma-separated question ids")
    parser.add_argument("--judge-model", help="model that grades correctness against the reference answers")
    parser.add_argument("--price-in", type=float, help="USD per 1M prompt tokens (for cost per query)")
    parser.add_argument("--price-out", type=float, help="USD per 1M completion tokens")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions (rate limits)")
    parser.add_argument("--dry-run", action="store_true", help="estimate prompt tokens only; no LLM calls")
    parser.add_argument("--max-consecutive-errors", type=int, default=3,
                        help="stop (and resume later) after this many failed questions in a row, e.g. a rate limit")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--out", help="JSONL results file (appended to; reruns skip finished questions)")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
