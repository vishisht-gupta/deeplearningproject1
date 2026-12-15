from __future__ import annotations

import argparse
import json

import pytest

from evaluation import evaluate, experiments
from evaluation.metrics import bootstrap_ci, precision_at_k, recall_at_k, reciprocal_rank
from tests.conftest import FakeChatProvider, FakeEmbedder, FakeReranker


def test_retrieval_metrics_page_and_chunk_level():
    ids, pages = ["c1", "c2", "c3"], [4, 2, 2]
    assert recall_at_k(ids, pages, set(), {2, 7}, 3) == 0.5
    assert precision_at_k(ids, pages, set(), {2}, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(ids, pages, set(), {2}) == 0.5
    assert recall_at_k(ids, pages, {"c3"}, set(), 2) == 0.0
    assert reciprocal_rank(ids, pages, {"c3"}, set()) == pytest.approx(1 / 3)


@pytest.fixture
def labelled_dataset(tmp_path):
    items = [
        {"id": "q1", "category": "simple", "question": "What is a Type II error?", "expected_answer":
         "Failing to reject a false null hypothesis.", "expected_pages": [2], "answerable": True},
        {"id": "q2", "category": "unanswerable", "question": "What is the capital of France?",
         "expected_answer": "", "expected_pages": [], "answerable": False},
    ]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"items": items}))
    return path


async def test_experiments_run_config(pdf_path, labelled_dataset, settings, monkeypatch):
    monkeypatch.setattr(experiments, "get_settings", lambda: settings)
    items = json.loads(labelled_dataset.read_text())["items"]
    result = await experiments.run_config(
        "hybrid_rrf_rerank", {}, pdf_path, items, FakeEmbedder(), FakeReranker(), k=5
    )
    assert result["questions"] == 1 and result["recall@5"] == 1.0 and result["mrr"] == 1.0


async def test_evaluate_end_to_end(pdf_path, labelled_dataset, settings, tmp_path, monkeypatch):
    from app.container import Container
    from app.memory.store import InMemoryKeyValueStore

    real_create = Container.create

    async def fake_create(s, **kw):
        return await real_create(s, embedder=FakeEmbedder(), reranker=FakeReranker(),
                                 chat_provider=FakeChatProvider(), kv=InMemoryKeyValueStore())

    monkeypatch.setattr(evaluate, "get_settings", lambda: settings)
    monkeypatch.setattr(evaluate.Container, "create", staticmethod(fake_create))
    out = tmp_path / "run.json"
    args = argparse.Namespace(pdf=[str(pdf_path)], dataset=str(labelled_dataset), k=5, out=str(out), tag=None,
                              judge=False, judge_model=None, images=False, suggest_labels=False, delay=0, only=None,
                              split=None)
    summary = await evaluate.run(args)
    assert summary["recall_at_5"] == 1.0 and summary["refusal_accuracy"] == 1.0
    assert summary["outcomes"] == {"answered_verified": 1, "correct_refusal": 1}
    assert summary["false_refusal_rate"] == 0.0 and summary["citation_page_accuracy"] == 1.0
    assert out.exists() and out.with_suffix(".ragas.jsonl").read_text().count("\n") == 2


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [1.0] * 12 + [0.0] * 8  # mean 0.6 over 20 questions
    low, high = bootstrap_ci(values)
    assert low < 0.6 < high and high - low > 0.2  # 20 questions -> a wide interval
    assert bootstrap_ci(values) == (low, high)  # fixed seed
    assert bootstrap_ci([None, 0.5]) == (0.5, 0.5) and bootstrap_ci([]) is None


async def test_judge_uses_a_separate_model_when_given(settings):
    from app.container import Container
    from app.memory.store import InMemoryKeyValueStore

    provider = FakeChatProvider(script=['{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'])
    seen = {}
    original = provider.complete

    async def spy(messages, *, model, temperature, max_tokens):
        seen["model"] = model
        return await original(messages, model=model, temperature=temperature, max_tokens=max_tokens)

    provider.complete = spy
    container = await Container.create(settings, embedder=FakeEmbedder(), reranker=FakeReranker(),
                                       chat_provider=provider, kv=InMemoryKeyValueStore())
    score = await evaluate.judge_faithfulness(container, "Some answer [S1].", ["ctx"], judge_model="judge-x")
    assert score == 0.5 and seen["model"] == "judge-x"
    await container.aclose()


async def test_two_documents_keep_their_page_labels_apart(tmp_path, settings, monkeypatch):
    # Page 2 of one PDF must not count as page 2 of another; questions are scoped to their document.
    import json

    from tests.conftest import PAGES, make_pdf

    stats = make_pdf(tmp_path / "statistics.pdf")
    other = make_pdf(tmp_path / "biology.pdf", pages=[
        [("heading", "Cells"), ("body", "Mitochondria produce most of the chemical energy needed by the cell.")],
        [("heading", "Genetics"), ("body", "A Type II error has no meaning in genetics; alleles are variant forms of a gene.")],
    ] + PAGES[2:])
    dataset = tmp_path / "ds.json"
    dataset.write_text(json.dumps({"items": [
        {"id": "s1", "category": "simple", "answerable": True, "question": "What is a Type II error?",
         "expected_answer": "Failing to reject a false null hypothesis.", "expected_pages": [2],
         "document": "statistics.pdf", "split": "test"},
        {"id": "b1", "category": "simple", "answerable": True, "question": "What do mitochondria produce?",
         "expected_answer": "Chemical energy.", "expected_pages": [1], "document": "biology.pdf", "split": "dev"},
    ]}))
    from app.container import Container
    from app.memory.store import InMemoryKeyValueStore

    real_create = Container.create

    async def fake_create(s, **kw):
        return await real_create(s, embedder=FakeEmbedder(), reranker=FakeReranker(),
                                 chat_provider=FakeChatProvider(), kv=InMemoryKeyValueStore())

    monkeypatch.setattr(evaluate, "get_settings", lambda: settings)
    monkeypatch.setattr(evaluate.Container, "create", staticmethod(fake_create))
    args = argparse.Namespace(pdf=[str(stats), str(other)], dataset=str(dataset), k=5, out=str(tmp_path / "r.json"),
                              tag=None, judge=False, judge_model=None, images=False, suggest_labels=False, delay=0,
                              only=None, split=None)
    summary = await evaluate.run(args)
    rows = {r["id"]: r for r in json.loads((tmp_path / "r.json").read_text())["rows"]}
    assert summary["config"]["documents"] == ["statistics.pdf", "biology.pdf"]
    assert all(p.startswith("statistics.pdf#") for p in rows["s1"]["retrieved_pages"])  # scoped to its document
    assert rows["s1"]["recall_at_k"] == 1.0 and rows["b1"]["recall_at_k"] == 1.0

    args.split, args.out = "dev", str(tmp_path / "dev.json")
    assert (await evaluate.run(args))["questions"] == 1


def test_outcome_taxonomy():
    from evaluation.data import outcome

    base = {"answerable": True, "refused": False, "status": "answered", "recall_at_k": 1.0, "candidate_recall": 1.0}
    assert outcome(base) == "answered_verified"
    assert outcome({**base, "recall_at_k": 0.0, "candidate_recall": 0.0}) == "answered_retrieval_miss"
    assert outcome({**base, "recall_at_k": 0.0}) == "answered_dropped_by_reranker"
    assert outcome({**base, "refused": True, "status": "no_answer"}) == "refused_despite_evidence"
    assert outcome({**base, "status": "answered_with_warnings"}) == "answered_failed_verification"
    assert outcome({**base, "answerable": False, "refused": False}) == "answered_unanswerable"
    assert outcome({**base, "status": "degraded"}) == "llm_unavailable"


def test_terminal_labelling_saves_each_answer_and_resumes(tmp_path, capsys):
    from evaluation import judge_agreement as ja

    rows = [{f: "" for f in ja.FIELDS} | {"key": f"final:q{i}", "id": f"q{i}", "question": f"Question {i}?",
             "reference_answer": "ref", "answer": "ans", "judge_verdict": "correct", "judge_reason": "SECRET"}
            for i in range(3)]
    path = tmp_path / "labels.csv"
    ja.write_labels(path, rows)
    replies = iter(["x", "c", "p misses the value 60", "q"])
    assert ja.label_rows(ja.read_labels(path), path, ask=lambda _: next(replies)) == 2
    saved = ja.read_labels(path)
    assert [r["human_verdict"] for r in saved] == ["correct", "partial", ""]
    assert saved[1]["human_note"] == "misses the value 60"
    out = capsys.readouterr().out
    assert "SECRET" not in out and "Type c, p, w, s or q." in out  # the judge's verdict is never shown
    replies = iter(["w"])  # a second session starts at the first unlabelled answer
    assert ja.label_rows(saved, path, ask=lambda _: next(replies)) == 1
    assert [r["human_verdict"] for r in ja.read_labels(path)] == ["correct", "partial", "wrong"]
    assert "3/3 done" in capsys.readouterr().out
