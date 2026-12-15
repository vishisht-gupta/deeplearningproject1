# Retrieval experiments: same dataset, different retrieval configurations.
#
# Runs retrieval only (no LLM calls, no Pinecone writes – each config gets a
# temporary local vector store), so it is free and repeatable. Use it to prove
# whether an upgrade actually helps before claiming it.
#
#     python -m evaluation.experiments --pdf statistics.pdf
#     python -m evaluation.experiments --pdf statistics.pdf --configs baseline_v1 hybrid_rrf_rerank
#
# Requires labelled ``expected_pages`` / ``relevant_chunk_ids`` in dataset.json.

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from app.config import get_settings
from app.container import Container
from app.memory.store import InMemoryKeyValueStore
from app.retrieval.embeddings import SentenceTransformerEmbedder
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_store import LocalVectorStore
from evaluation.data import expected_keys, is_multi_document, load_dataset, page_key, scope
from evaluation.metrics import bootstrap_ci, mean, percentiles, precision_at_k, recall_at_k, reciprocal_rank

_DESCRIPTION = (
    "Retrieval experiments: same dataset, different retrieval configurations.\n"
    "\n"
    "Runs retrieval only (no LLM calls, no Pinecone writes \u2013 each config gets a\n"
    "temporary local vector store), so it is free and repeatable. Use it to prove\n"
    "whether an upgrade actually helps before claiming it.\n"
    "\n"
    "    python -m evaluation.experiments --pdf statistics.pdf\n"
    "    python -m evaluation.experiments --pdf statistics.pdf --configs baseline_v1 hybrid_rrf_rerank\n"
    "\n"
    "Requires labelled ``expected_pages`` / ``relevant_chunk_ids`` in dataset.json.\n"
)


ROOT = Path(__file__).resolve().parent

CONFIGS: dict[str, dict] = {
    # reproduces the v1 pipeline: 500/50 recursive chunks, append-merge, rerank
    "baseline_v1": {"chunk_strategy": "recursive", "chunk_size": 500, "chunk_overlap": 50, "fusion_mode": "append",
                    "dense_top_k": 10, "bm25_top_k": 10},
    "dense_only": {"retrieval_mode": "dense", "rerank_enabled": False},
    "bm25_only": {"retrieval_mode": "bm25", "rerank_enabled": False},
    "hybrid_rrf": {"rerank_enabled": False},
    "hybrid_rrf_rerank": {},
    "recursive_rrf_rerank": {"chunk_strategy": "recursive"},
    "parent_child_rrf_rerank": {"chunk_strategy": "parent_child", "chunk_size": 400},
}


async def run_config(name, overrides, pdf: Path | list[Path], dataset, embedder, reranker, k: int) -> dict:
    pdfs = pdf if isinstance(pdf, list) else [pdf]
    multi = is_multi_document(dataset)
    with tempfile.TemporaryDirectory() as tmp:
        settings = get_settings().model_copy(update={"data_dir": Path(tmp), "vector_backend": "local", **overrides})
        container = await Container.create(
            settings,
            embedder=embedder,
            reranker=reranker if settings.rerank_enabled else None,
            vector_store=LocalVectorStore(Path(tmp) / "vectors"),
            kv=InMemoryKeyValueStore(),
        )
        name_to_id, chunks = {}, 0
        for path in pdfs:
            report = await container.ingestion.ingest(path, path.name, analyze_images=False)
            name_to_id[path.name] = report.document_id
            chunks += report.text_chunks
        recalls, precisions, rrs, latencies, question_ids = [], [], [], [], []
        for item in dataset:
            rel_ids, rel_pages = set(item.get("relevant_chunk_ids") or []), expected_keys(item, multi)
            if not item["answerable"] or not (rel_ids or rel_pages):
                continue
            plan = container.router.plan(item["question"])
            start = time.perf_counter()
            result = container.retriever.retrieve(plan, scope(item, name_to_id))
            latencies.append((time.perf_counter() - start) * 1000)
            ids = [c.chunk.chunk_id for c in result.contexts]
            pages = [page_key(c.chunk.document_name, c.chunk.page, multi) for c in result.contexts]
            recalls.append(recall_at_k(ids, pages, rel_ids, rel_pages, k))
            precisions.append(precision_at_k(ids, pages, rel_ids, rel_pages, k))
            rrs.append(reciprocal_rank(ids, pages, rel_ids, rel_pages))
            question_ids.append(item["id"])
        await container.aclose()
        return {
            "config": name,
            "chunks": chunks,
            "questions": len(recalls),
            f"recall@{k}": mean(recalls),
            f"recall@{k}_ci95": bootstrap_ci(recalls),
            f"precision@{k}": mean(precisions),
            "mrr": mean(rrs),
            "mrr_ci95": bootstrap_ci(rrs),
            "retrieval_latency_ms": percentiles(latencies),
            # per question, in dataset order: lets two configs be compared pairwise (metrics.paired_bootstrap_diff)
            "per_question": {"ids": question_ids, "recall": recalls, "rr": rrs},
        }


async def main_async(args) -> None:
    dataset = load_dataset(args.dataset, args.only, args.split)
    if not any(i.get("expected_pages") or i.get("relevant_chunk_ids") for i in dataset):
        raise SystemExit("No labelled questions in the dataset – fill expected_pages first (see --suggest-labels in evaluate.py).")
    base = get_settings()
    embedder = SentenceTransformerEmbedder(base.embedding_model, base.model_device, base.embedding_batch_size,
                                           base.embedding_query_instruction)
    reranker = CrossEncoderReranker(base.reranker_model, base.model_device)
    results = []
    for name in args.configs or CONFIGS:
        print(f"→ {name}")
        results.append(await run_config(name, CONFIGS[name], [Path(p) for p in args.pdf], dataset, embedder, reranker, args.k))

    def ci(interval):
        return "" if not interval else f" ({interval[0]}–{interval[1]})"

    header = f"| config | chunks | questions | Recall@{args.k} (95% CI) | Precision@{args.k} | MRR (95% CI) | p95 ms |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['config']} | {r['chunks']} | {r['questions']} | {r[f'recall@{args.k}']}{ci(r[f'recall@{args.k}_ci95'])} | "
            f"{r[f'precision@{args.k}']} | {r['mrr']}{ci(r['mrr_ci95'])} | {r['retrieval_latency_ms']['p95']} |"
        )
    table = "\n".join(lines)
    print("\n" + table)
    out = ROOT / "results" / f"experiments-{time.strftime('%Y%m%d-%H%M%S')}"
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))
    out.with_suffix(".md").write_text(table + "\n")
    print(f"\nSaved {out}.json / .md")


def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", required=True, nargs="+", help="one or more PDFs (see evaluation/data.py)")
    parser.add_argument("--dataset", default=str(ROOT / "dataset.json"))
    parser.add_argument("--split", choices=["dev", "test"], help="use only this part of the dataset")
    parser.add_argument("--only", help="comma-separated question ids")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--configs", nargs="*", choices=list(CONFIGS))
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
