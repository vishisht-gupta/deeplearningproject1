# Fine-tuning pipeline. The data steps run offline with fakes; the training step
# runs only where torch, transformers, sentence-transformers and datasets are
# installed (pip install -r requirements-train.txt), on a tiny random model.

from __future__ import annotations

import json
import re

import pytest

from training import finetune
from tests.conftest import FakeEmbedder


@pytest.fixture
def chunks(pdf_path, settings, monkeypatch):
    monkeypatch.setattr(finetune, "get_settings", lambda: settings)
    return finetune.load_chunks([pdf_path])


def test_guard_covers_only_test_split_answer_pages():
    dataset = [
        {"id": "a", "answerable": True, "split": "test", "expected_pages": [2]},
        {"id": "b", "answerable": True, "split": "dev", "expected_pages": [1]},
        {"id": "c", "answerable": True, "split": "test", "expected_pages": [3], "document": "other.pdf"},
        {"id": "d", "answerable": False, "split": "test", "expected_pages": []},
    ]
    assert finetune.guarded_pages(dataset, ["statistics.pdf"]) == {("statistics.pdf", 2), ("other.pdf", 3)}


async def test_synthesize_skips_guarded_pages_and_resumes(chunks, container, fake_llm, tmp_path):
    out = tmp_path / "synth.jsonl"
    fake_llm.script = ['{"questions": ["How is spread measured?", "Why square the differences?"]}'] * 10
    guarded = {("statistics.pdf", 2)}
    stats = await finetune.synthesize(chunks, guarded, container.llm, None, 2, out, min_chars=40)
    rows = finetune.read_jsonl(out)
    assert stats["questions_written"] == len(rows) > 0 and stats["skipped_test_pages"] > 0
    assert all(r["page"] != 2 for r in rows) and rows[0]["query"] == "How is spread measured?"
    calls = len(fake_llm.calls)
    await finetune.synthesize(chunks, guarded, container.llm, None, 2, out, min_chars=40)
    assert len(fake_llm.calls) == calls  # finished chunks are not asked again


def test_hard_negatives_exclude_the_positive_and_its_page(chunks):
    positive = next(c for c in chunks if "variance" in c.text.lower())
    queries = [{"query": "What is variance?", "chunk_id": positive.chunk_id}]
    (row,) = finetune.mine_negatives(queries, chunks, FakeEmbedder(), n_negatives=2)
    same_page = {c.text for c in chunks if c.page == positive.page}
    assert row["positive"] == positive.text and row["negatives"]
    assert not set(row["negatives"]) & same_page


def test_split_by_chunk_never_shares_a_chunk():
    rows = [{"chunk_id": f"c{i % 10}", "query": str(i)} for i in range(40)]
    train, val = finetune.split_by_chunk(rows)
    assert {r["chunk_id"] for r in train}.isdisjoint({r["chunk_id"] for r in val}) and len(val) == 4


def test_paired_difference_and_table():
    from evaluation.metrics import paired_bootstrap_diff

    d = paired_bootstrap_diff([0, 0, 1, 1, 0, 1], [1, 1, 1, 1, 0, 1])
    assert d["mean_diff"] == round(2 / 6, 4) and d["improved"] == 2 and d["worse"] == 0 and d["ci95"][0] >= 0
    row = {"setup": "dense_only", "questions": 6, "recall_base": 0.5, "recall_tuned": 0.83, "recall_diff": d,
           "mrr_base": 0.5, "mrr_tuned": 0.8, "mrr_diff": d}
    assert "| dense_only | 6 | 0.500 | 0.830 | +0.333" in finetune.compare_table([row])


def _tiny_model(path, texts, cross: bool):
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    words = sorted({w for t in texts for w in re.findall(r"[a-z0-9]+", t.lower())})
    path.mkdir(parents=True)
    (path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=256, num_labels=1)
    (BertForSequenceClassification if cross else BertModel)(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("target", ["embedder", "reranker"])
def test_training_keeps_best_epoch_and_loads_in_the_app(chunks, tmp_path, target):
    for module in ("torch", "datasets", "sentence_transformers", "transformers"):
        pytest.importorskip(module)
    texts = [c.text for c in chunks]
    queries = ["what is variance", "what is a type ii error", "what is the central limit theorem", "what is a p value"]
    triplets = [{"query": q, "positive": texts[i % len(texts)], "negatives": [texts[(i + 1) % len(texts)]],
                 "chunk_id": f"c{i}"} for i, q in enumerate(queries * 3)]
    base = _tiny_model(tmp_path / "base", texts + queries, cross=target == "reranker")
    log = finetune.train(target, triplets, base, tmp_path / "out", epochs=2, batch_size=4, learning_rate=1e-3,
                         max_seq_length=64)
    assert log["val_questions"] > 0 and len(log["eval_loss_by_epoch"]) == 2 and log["best_epoch"] in (1.0, 2.0)
    assert json.loads((tmp_path / "out" / "training_log.json").read_text())["target"] == target
    if target == "embedder":
        from app.retrieval.embeddings import SentenceTransformerEmbedder

        assert SentenceTransformerEmbedder(str(tmp_path / "out")).embed_query("variance").shape == (32,)
    else:
        from app.retrieval.reranker import CrossEncoderReranker

        scores = CrossEncoderReranker(str(tmp_path / "out")).score("variance", texts[:2])
        assert len(scores) == 2 and all(0 <= s <= 1 for s in scores)


async def test_compare_runs_base_and_tuned_on_the_same_questions(chunks, pdf_path, settings, tmp_path, monkeypatch):
    for module in ("torch", "datasets", "sentence_transformers", "transformers"):
        pytest.importorskip(module)
    from evaluation import experiments

    texts = [c.text for c in chunks] + ["what is a type ii error"]
    emb = _tiny_model(tmp_path / "emb", texts, cross=False)
    tuned = _tiny_model(tmp_path / "emb_tuned", texts, cross=False)
    ce = _tiny_model(tmp_path / "ce", texts, cross=True)
    s = settings.model_copy(update={"embedding_model": emb, "reranker_model": ce})
    monkeypatch.setattr(finetune, "get_settings", lambda: s)
    monkeypatch.setattr(experiments, "get_settings", lambda: s)
    dataset = [{"id": "q1", "answerable": True, "question": "What is a Type II error?", "expected_pages": [2],
                "split": "test"}]
    rows = await finetune.compare("embedder", [pdf_path], dataset, tuned)
    assert [r["setup"] for r in rows] == ["dense_only", "hybrid_rrf_rerank"]
    assert all(r["questions"] == 1 and r["recall_diff"] is not None for r in rows)
    assert "dense_only" in finetune.compare_table(rows)
