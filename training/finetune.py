# Fine-tune the BGE embedder (contrastive) or the cross-encoder reranker on your own documents.
#
#     pip install -r requirements-train.txt
#     PDF=evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf
#     python -m training.finetune synth   --pdf $PDF --model qwen/qwen3.8-27b
#     python -m training.finetune mine    --pdf $PDF
#     python -m training.finetune train   --target embedder            # or: --target reranker
#     python -m training.finetune compare --pdf $PDF --target embedder
#
# What makes the result honest:
#
# 1. synth  An LLM writes questions for each chunk, in its own words. Chunks on
#           the pages that answer any TEST-split question in evaluation/dataset.json
#           are skipped, so training never sees the passages the final test asks about.
# 2. mine   Hard negatives: the chunks the base embedder ranks highest that are
#           not the positive and not on the same page (a chunk on the same page
#           may also answer the question: treating it as wrong would teach the
#           model the wrong thing).
# 3. train  embedder: MultipleNegativesRankingLoss, a contrastive (InfoNCE)
#           loss: each question's positive must score above its hard negative
#           and above every other passage in the batch.
#           reranker: binary cross-entropy on (question, passage, 1 or 0).
#           A 10% validation split (by chunk, so no chunk is in both) is scored
#           every epoch, and the epoch with the lowest validation loss is kept:
#           with a few hundred questions, overfitting starts within 2-3 epochs.
# 4. compare  Base against fine-tuned model on the human-written questions of
#           the test split, question by question, with a paired bootstrap
#           interval on the difference. Synthetic questions are never used to
#           report the result.
#
# Training on CPU is slow for bge-large (~335M parameters): start with
# --epochs 1 and --max-seq-length 256; a GPU (e.g. a free Colab T4) is much faster.

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.ingestion.chunker import Chunker
from app.ingestion.metadata import Chunk
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.pipeline import document_id_for, sha256_file
from evaluation.data import load_dataset

_DESCRIPTION = (
    "Fine-tune the BGE embedder (contrastive) or the cross-encoder reranker on your own documents.\n"
    "\n"
    "    pip install -r requirements-train.txt\n"
    "    PDF=evaluation/docs/Compiler_Design_Module_III_PYQ_Session_and_Practice_Solved.pdf\n"
    "    python -m training.finetune synth   --pdf $PDF --model qwen/qwen3.8-27b\n"
    "    python -m training.finetune mine    --pdf $PDF\n"
    "    python -m training.finetune train   --target embedder            # or: --target reranker\n"
    "    python -m training.finetune compare --pdf $PDF --target embedder\n"
    "\n"
    "What makes the result honest:\n"
    "\n"
    "1. synth  An LLM writes questions for each chunk, in its own words. Chunks on\n"
    "          the pages that answer any TEST-split question in evaluation/dataset.json\n"
    "          are skipped, so training never sees the passages the final test asks about.\n"
    "2. mine   Hard negatives: the chunks the base embedder ranks highest that are\n"
    "          not the positive and not on the same page (a chunk on the same page\n"
    "          may also answer the question: treating it as wrong would teach the\n"
    "          model the wrong thing).\n"
    "3. train  embedder: MultipleNegativesRankingLoss, a contrastive (InfoNCE)\n"
    "          loss: each question's positive must score above its hard negative\n"
    "          and above every other passage in the batch.\n"
    "          reranker: binary cross-entropy on (question, passage, 1 or 0).\n"
    "          A 10% validation split (by chunk, so no chunk is in both) is scored\n"
    "          every epoch, and the epoch with the lowest validation loss is kept:\n"
    "          with a few hundred questions, overfitting starts within 2-3 epochs.\n"
    "4. compare  Base against fine-tuned model on the human-written questions of\n"
    "          the test split, question by question, with a paired bootstrap\n"
    "          interval on the difference. Synthetic questions are never used to\n"
    "          report the result.\n"
    "\n"
    "Training on CPU is slow for bge-large (~335M parameters): start with\n"
    "--epochs 1 and --max-seq-length 256; a GPU (e.g. a free Colab T4) is much faster.\n"
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SYNTH_PROMPT = (
    "Here is a passage from a document.\n"
    "\n"
    "<<<\n"
    "{text}\n"
    ">>>\n"
    "\n"
    "Write {n} different questions that a student could ask and that this passage answers.\n"
    "Use your own words: do not copy any phrase of four or more words from the passage.\n"
    "Vary the style (a definition, a \"why\", a calculation, a comparison) where the passage allows.\n"
    "Return JSON only: {{\"questions\": [\"...\", \"...\"]}}"
)


# chunks
def load_chunks(pdfs: list[Path]) -> list[Chunk]:
    # The same chunks the app indexes (same parser, chunker and settings), without embedding them.
    s = get_settings()
    chunker = Chunker(s.chunk_strategy, s.chunk_size, s.chunk_overlap, s.parent_chunk_size, s.min_chunk_chars,
                      s.embedding_model)
    chunks: list[Chunk] = []
    for pdf in pdfs:
        document = parse_pdf(pdf)
        made, _parents = chunker.chunk(document, document_id_for(sha256_file(pdf)), pdf.name)
        chunks.extend(c for c in made if c.modality == "text")
    return chunks


def guarded_pages(dataset: list[dict], pdf_names: list[str]) -> set[tuple[str, int]]:
    # (document, page) pairs that answer a test-split question: never used for training.
    guarded = set()
    for item in dataset:
        if item.get("split") != "test" or not item.get("answerable"):
            continue
        names = [item["document"]] if item.get("document") else pdf_names
        for page in item.get("expected_pages") or []:
            if isinstance(page, str) and "#" in page:  # "<file>#<page>" form
                name, number = page.rsplit("#", 1)
                guarded.add((name, int(number)))
            else:
                guarded.update((name, int(page)) for name in names)
    return guarded


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# 1. synthetic queries
async def synthesize(chunks: list[Chunk], guarded: set, llm, model: str | None, per_chunk: int, out: Path,
                     min_chars: int = 200, delay: float = 0.0, max_chunks: int | None = None) -> dict:
    from evaluation.ablation import parse_json_object

    done = {r["chunk_id"] for r in read_jsonl(out)}
    usable = [c for c in chunks if len(c.text) >= min_chars and (c.document_name, c.page) not in guarded]
    skipped_guard = sum((c.document_name, c.page) in guarded for c in chunks)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = failed = 0
    for chunk in usable[:max_chunks]:
        if chunk.chunk_id in done:
            continue
        try:
            response = await llm.complete(
                [{"role": "user", "content": SYNTH_PROMPT.format(text=chunk.text[:3000], n=per_chunk)}],
                temperature=0.7, model=model or llm.model,
            )
            questions = [q.strip() for q in (parse_json_object(response.text) or {}).get("questions", [])
                         if isinstance(q, str) and q.strip()]
        except Exception as exc:  # rate limit etc.: rerun later, finished chunks are kept
            print(f"{chunk.chunk_id}: {type(exc).__name__}")
            failed += 1
            continue
        with out.open("a", encoding="utf-8") as handle:
            for question in questions[:per_chunk]:
                handle.write(json.dumps({"query": question, "chunk_id": chunk.chunk_id, "document": chunk.document_name,
                                         "page": chunk.page}, ensure_ascii=False) + "\n")
                written += 1
        await asyncio.sleep(delay)
    return {"usable_chunks": len(usable), "skipped_test_pages": skipped_guard, "questions_written": written,
            "failed_chunks": failed}


# 2. hard negatives
def mine_negatives(queries: list[dict], chunks: list[Chunk], embedder, n_negatives: int = 3,
                   guarded: set | None = None) -> list[dict]:
    # For each (query, positive chunk): the top-ranked chunks that are neither the positive nor on its page.
    guarded = guarded or set()
    by_id = {c.chunk_id: c for c in chunks}
    queries = [q for q in queries if q["chunk_id"] in by_id]
    pool = [c for c in chunks if (c.document_name, c.page) not in guarded]
    doc_vectors = np.asarray(embedder.embed_documents([c.text for c in pool]))
    triplets = []
    for q in queries:
        positive = by_id[q["chunk_id"]]
        scores = doc_vectors @ np.asarray(embedder.embed_query(q["query"]))
        negatives = []
        for index in np.argsort(-scores):
            candidate = pool[int(index)]
            if candidate.chunk_id == positive.chunk_id or (candidate.document_name, candidate.page) == (
                positive.document_name, positive.page
            ):
                continue
            negatives.append(candidate.text)
            if len(negatives) == n_negatives:
                break
        if negatives:
            triplets.append({"query": q["query"], "positive": positive.text, "negatives": negatives,
                             "chunk_id": positive.chunk_id})
    return triplets


def split_by_chunk(rows: list[dict], val_share: float = 0.1, seed: int = 0) -> tuple[list[dict], list[dict]]:
    # Train/validation split by positive chunk, so no chunk appears on both sides.
    chunk_ids = sorted({r["chunk_id"] for r in rows})
    random.Random(seed).shuffle(chunk_ids)
    n_val = max(1, round(len(chunk_ids) * val_share)) if len(chunk_ids) > 1 else 0
    val_ids = set(chunk_ids[:n_val])
    return [r for r in rows if r["chunk_id"] not in val_ids], [r for r in rows if r["chunk_id"] in val_ids]


# 3. training
def resolve_device(device: str) -> str:
    # 'auto' -> 'cuda' when a GPU is available (e.g. Colab), else 'cpu'.
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def train(target: str, triplets: list[dict], base_model: str, out_dir: Path, *, epochs: int = 2, batch_size: int = 16,
          learning_rate: float = 2e-5, max_seq_length: int = 256, query_instruction: str = "", seed: int = 0,
          device: str = "auto") -> dict:
    from datasets import Dataset

    device = resolve_device(device)

    train_rows, val_rows = split_by_chunk(triplets, seed=seed)
    common = dict(output_dir=str(out_dir / "checkpoints"), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                  per_device_eval_batch_size=batch_size, learning_rate=learning_rate, warmup_ratio=0.1, seed=seed,
                  eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                  metric_for_best_model="eval_loss", greater_is_better=False, save_total_limit=1, logging_steps=10,
                  report_to="none", use_cpu=device == "cpu",
                  fp16=device.startswith("cuda"))  # half precision on a GPU: ~2x faster, half the memory
    if target == "embedder":
        from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

        def to_dataset(rows):  # queries get the same instruction prefix as at search time
            return Dataset.from_dict({"anchor": [query_instruction + r["query"] for r in rows],
                                      "positive": [r["positive"] for r in rows],
                                      "negative": [r["negatives"][0] for r in rows]})

        model = SentenceTransformer(base_model, device=device)
        model.max_seq_length = max_seq_length
        trainer = SentenceTransformerTrainer(
            model=model, args=SentenceTransformerTrainingArguments(**common), train_dataset=to_dataset(train_rows),
            eval_dataset=to_dataset(val_rows), loss=MultipleNegativesRankingLoss(model),
        )
    elif target == "reranker":
        from sentence_transformers import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
        from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

        def to_dataset(rows):
            queries, passages, labels = [], [], []
            for r in rows:
                for passage, label in [(r["positive"], 1.0)] + [(n, 0.0) for n in r["negatives"]]:
                    queries.append(r["query"])
                    passages.append(passage)
                    labels.append(label)
            return Dataset.from_dict({"query": queries, "passage": passages, "label": labels})

        model = CrossEncoder(base_model, device=device, num_labels=1, max_length=max_seq_length)
        trainer = CrossEncoderTrainer(
            model=model, args=CrossEncoderTrainingArguments(**common), train_dataset=to_dataset(train_rows),
            eval_dataset=to_dataset(val_rows), loss=BinaryCrossEntropyLoss(model),
        )
    else:
        raise ValueError(f"unknown target {target!r}")

    start = time.perf_counter()
    result = trainer.train()
    model.save_pretrained(str(out_dir))
    eval_losses = [{"epoch": h["epoch"], "eval_loss": h["eval_loss"]} for h in trainer.state.log_history if "eval_loss" in h]
    log = {
        "target": target, "base_model": base_model, "train_questions": len(train_rows), "val_questions": len(val_rows),
        "epochs": epochs, "learning_rate": learning_rate, "batch_size": batch_size, "train_loss": result.training_loss,
        "eval_loss_by_epoch": eval_losses,
        "best_epoch": min(eval_losses, key=lambda e: e["eval_loss"])["epoch"] if eval_losses else None,
        "minutes": round((time.perf_counter() - start) / 60, 1), "saved_to": str(out_dir),
    }
    (out_dir / "training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


# 4. comparison on human-written questions
def compare_table(rows: list[dict]) -> str:
    def ci(d):
        return "–" if not d else f"{d['mean_diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"

    lines = ["| setup | questions | Recall@5 base | Recall@5 tuned | difference (95% CI) | MRR base | MRR tuned | "
             "difference (95% CI) | better / worse / same |", "|" + "---|" * 9]
    for r in rows:
        d = r["recall_diff"]
        lines.append(f"| {r['setup']} | {r['questions']} | {r['recall_base']:.3f} | {r['recall_tuned']:.3f} | "
                     f"{ci(d)} | {r['mrr_base']:.3f} | {r['mrr_tuned']:.3f} | {ci(r['mrr_diff'])} | "
                     f"{d['improved']} / {d['worse']} / {d['same']} |" if d else f"| {r['setup']} | 0 | – |")
    return "\n".join(lines)


async def compare(target: str, pdfs: list[Path], dataset: list[dict], tuned_path: str, k: int = 5) -> list[dict]:
    from app.retrieval.embeddings import SentenceTransformerEmbedder
    from app.retrieval.reranker import CrossEncoderReranker
    from evaluation.experiments import CONFIGS, run_config
    from evaluation.metrics import paired_bootstrap_diff

    s = get_settings()
    base_embedder = SentenceTransformerEmbedder(s.embedding_model, s.model_device, s.embedding_batch_size,
                                                s.embedding_query_instruction)
    base_reranker = CrossEncoderReranker(s.reranker_model, s.model_device)
    if target == "embedder":
        tuned = SentenceTransformerEmbedder(tuned_path, s.model_device, s.embedding_batch_size, s.embedding_query_instruction)
        variants = {name: ((base_embedder, base_reranker), (tuned, base_reranker)) for name in ("dense_only", "hybrid_rrf_rerank")}
    else:
        tuned = CrossEncoderReranker(tuned_path, s.model_device)
        variants = {"hybrid_rrf_rerank": ((base_embedder, base_reranker), (base_embedder, tuned))}
    rows = []
    for name, (before, after) in variants.items():
        base = await run_config(name, CONFIGS[name], pdfs, dataset, *before, k)
        new = await run_config(name, CONFIGS[name], pdfs, dataset, *after, k)
        assert base["per_question"]["ids"] == new["per_question"]["ids"]
        rows.append({
            "setup": name, "questions": base["questions"],
            "recall_base": base[f"recall@{k}"], "recall_tuned": new[f"recall@{k}"],
            "recall_diff": paired_bootstrap_diff(base["per_question"]["recall"], new["per_question"]["recall"]),
            "mrr_base": base["mrr"], "mrr_tuned": new["mrr"],
            "mrr_diff": paired_bootstrap_diff(base["per_question"]["rr"], new["per_question"]["rr"]),
        })
    return rows


# CLI
def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("synth", "mine", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--pdf", required=True, nargs="+")
        p.add_argument("--dataset", default=str(ROOT.parent / "evaluation" / "dataset.json"))
    sub.choices["synth"].add_argument("--model", help="LLM that writes the questions (default: LLM_MODEL)")
    sub.choices["synth"].add_argument("--per-chunk", type=int, default=2)
    sub.choices["synth"].add_argument("--max-chunks", type=int)
    sub.choices["synth"].add_argument("--delay", type=float, default=2.0)
    sub.choices["mine"].add_argument("--negatives", type=int, default=3)
    tr = sub.add_parser("train")
    for p in (tr, sub.choices["compare"]):
        p.add_argument("--target", choices=["embedder", "reranker"], default="embedder")
    tr.add_argument("--base-model", help="default: EMBEDDING_MODEL or RERANKER_MODEL")
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--learning-rate", type=float, default=2e-5)
    tr.add_argument("--max-seq-length", type=int, default=256)
    tr.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda")
    sub.choices["compare"].add_argument("--split", default="test", choices=["dev", "test"])
    sub.choices["compare"].add_argument("--tuned", help="fine-tuned model folder (default: training/models/<target>)")
    args = parser.parse_args()
    s = get_settings()
    synth_path, triplets_path = DATA / "synthetic_queries.jsonl", DATA / "triplets.jsonl"

    if args.cmd == "synth":
        from app.container import Container

        pdfs = [Path(p) for p in args.pdf]
        chunks = load_chunks(pdfs)
        guarded = guarded_pages(load_dataset(args.dataset), [p.name for p in pdfs])

        async def run():
            container = await Container.create(s.model_copy(update={"vector_backend": "local"}))
            try:
                return await synthesize(chunks, guarded, container.llm, args.model, args.per_chunk, synth_path,
                                        delay=args.delay, max_chunks=args.max_chunks)
            finally:
                await container.aclose()

        print(json.dumps(asyncio.run(run()), indent=2), f"\n-> {synth_path}")
    elif args.cmd == "mine":
        from app.retrieval.embeddings import SentenceTransformerEmbedder

        pdfs = [Path(p) for p in args.pdf]
        guarded = guarded_pages(load_dataset(args.dataset), [p.name for p in pdfs])
        embedder = SentenceTransformerEmbedder(s.embedding_model, s.model_device, s.embedding_batch_size,
                                               s.embedding_query_instruction)
        triplets = mine_negatives(read_jsonl(synth_path), load_chunks(pdfs), embedder, args.negatives, guarded)
        write_jsonl(triplets_path, triplets)
        print(f"{len(triplets)} (question, positive, negatives) rows -> {triplets_path}")
    elif args.cmd == "train":
        base = args.base_model or (s.embedding_model if args.target == "embedder" else s.reranker_model)
        if resolve_device(args.device) == "cpu":
            print("Training on CPU. A large model such as bge-large can need more RAM than a laptop has and take "
                  "minutes per step; a free Colab GPU finishes in a few minutes (training/colab_finetune.ipynb). "
                  "On CPU, try --batch-size 4 --max-seq-length 128.")
        log = train(args.target, read_jsonl(triplets_path), base, MODELS / args.target, epochs=args.epochs,
                    batch_size=args.batch_size, learning_rate=args.learning_rate, max_seq_length=args.max_seq_length,
                    query_instruction=s.embedding_query_instruction if args.target == "embedder" else "",
                    device=args.device)
        print(json.dumps(log, indent=2))
    else:
        rows = asyncio.run(compare(args.target, [Path(p) for p in args.pdf], load_dataset(args.dataset, split=args.split),
                                   args.tuned or str(MODELS / args.target)))
        table = compare_table(rows)
        print(table)
        RESULTS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        (RESULTS / f"compare-{args.target}-{stamp}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (RESULTS / f"compare-{args.target}-{stamp}.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
