# Offline tests for the end-to-end ablation / long-context baseline (fake models and LLM).

from __future__ import annotations

from evaluation import ablation
from tests.conftest import FakeChatProvider, FakeEmbedder, FakeReranker

ITEMS = [
    {"id": f"q{i:02d}", "category": "simple", "answerable": i <= 8, "question": "What is a Type II error?",
     "expected_answer": "Failing to reject a false null hypothesis.", "expected_pages": [2] if i <= 8 else []}
    for i in range(1, 11)
]


def test_stratified_sample_is_fixed_and_keeps_unanswerable_share():
    sample = ablation.stratified_sample(ITEMS, 5, seed=1)
    assert len(sample) == 5 and sum(not i["answerable"] for i in sample) == 1
    assert sample == ablation.stratified_sample(ITEMS, 5, seed=1)
    assert ablation.stratified_sample(ITEMS, None) == ITEMS


def test_parse_json_object_ignores_thinking_and_fences():
    reply = '<think>maybe {"verdict": "wrong"}</think>\n```json\n{"verdict": "correct", "reason": "ok"}\n```'
    assert ablation.parse_json_object(reply) == {"verdict": "correct", "reason": "ok"}
    assert ablation.parse_json_object("no json here") is None


def test_parse_json_object_handles_braces_inside_strings():
    # q17's reference answer contains "{ action }"; the judge quoted it in its reason
    reply = '{"verdict": "partial", "reason": "omits the { action } part of the rule"}'
    assert ablation.parse_json_object(reply) == {"verdict": "partial", "reason": "omits the { action } part of the rule"}
    nested = 'Result: {"verdict": "correct", "detail": {"missing": []}} done'
    assert ablation.parse_json_object(nested)["verdict"] == "correct"


def test_judge_failure_is_detected_for_resume():
    assert ablation.judge_failed({"verdict_reason": "judge failed: RateLimitError: limit reached"})
    assert not ablation.judge_failed({"verdict": "correct", "verdict_reason": "matches"})
    assert not ablation.judge_failed({})


def test_cost_needs_both_prices():
    assert ablation.cost_usd(1_000_000, 500_000, 0.15, 0.60) == 0.45
    assert ablation.cost_usd(1000, 10, None, 0.6) is None


async def test_long_context_sends_every_chunk_and_costs_more_tokens(settings, pdf_path, tmp_path, monkeypatch):
    small = settings.model_copy(update={"final_top_k": 1})  # the test PDF is tiny: keep retrieval to one passage
    monkeypatch.setattr(ablation, "get_settings", lambda: small)
    llm = FakeChatProvider()
    long_ctx = await ablation.prepare("long_context", pdf_path, tmp_path, FakeEmbedder(), FakeReranker(), llm)
    rag = await ablation.prepare("hybrid_rerank", pdf_path, tmp_path, FakeEmbedder(), FakeReranker(), llm)
    item = ITEMS[0]

    n_chunks = len(long_ctx.container.documents.all_chunks([long_ctx.document_id]))
    assert ablation.estimate(long_ctx, item) > ablation.estimate(rag, item)

    row = await ablation.answer(long_ctx, item)
    sent = llm.calls[-1][-1]["content"]
    assert sent.count("<<<") == n_chunks and row["status"] == "answered" and row["prompt_tokens"] == 100
    assert row["cited_pages"] == [1] and row["retrieved_pages"] == []

    rag_row = await ablation.answer(rag, item)
    assert rag_row["status"] == "answered" and rag_row["retrieved_pages"] and 2 in rag_row["cited_pages"]
    await long_ctx.container.aclose()
    await rag.container.aclose()


async def test_grade_and_summary(settings, pdf_path, tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "get_settings", lambda: settings)
    judge = FakeChatProvider(script=['{"verdict": "partial", "reason": "missing one fact"}',
                                     '{"verdict": "correct", "reason": "cut off mid-str',  # truncated reply
                                     ValueError("daily token limit reached")])
    p = await ablation.prepare("hybrid", pdf_path, tmp_path, FakeEmbedder(), FakeReranker(), judge)
    assert await ablation.grade(p.container, ITEMS[0], "Some answer [S1].", "judge-x") == ("partial", "missing one fact")
    assert await ablation.grade(p.container, ITEMS[0], "I don't have that information in the provided documents.", "j") == (
        "wrong", "refused an answerable question")
    assert await ablation.grade(p.container, ITEMS[9], "anything", "judge-x") == (None, None)  # unanswerable: not graded
    assert (await ablation.grade(p.container, ITEMS[0], "Some answer [S1].", "judge-x"))[0] == "correct"
    verdict, reason = await ablation.grade(p.container, ITEMS[0], "Some answer [S1].", "judge-x")
    assert verdict is None and reason.startswith("judge failed: ValueError: daily token limit")
    await p.container.aclose()

    base = {"setup": "s", "prompt_tokens": 1000, "completion_tokens": 100, "latency_ms": 1000.0,
            "retrieved_pages": [2], "cited_pages": [2], "expected_pages": [2]}
    rows = [
        {**base, "id": "a", "answerable": True, "status": "answered", "verdict": "correct"},
        {**base, "id": "b", "answerable": True, "status": "answered", "verdict": "partial"},
        {**base, "id": "c", "answerable": True, "status": "no_answer", "verdict": "wrong"},
        {**base, "id": "d", "answerable": False, "status": "no_answer", "expected_pages": []},
        {**base, "id": "e", "answerable": True, "status": "error", "error": "RateLimitError"},
    ]
    (s,) = ablation.summarize(rows, price_in=1.0, price_out=2.0)
    assert s["errors"] == 1 and s["graded"] == 3 and s["fully_correct"] == 1
    assert s["correctness"] == 0.5 and s["refusal_accuracy"] == 1.0
    assert round(s["false_refusal_rate"], 3) == 0.333 and s["cited_page_accuracy"] == 1.0
    assert s["cost_per_query_usd"] == 0.0012
    assert "| s | 5 | 1 |" in ablation.markdown_table([s])


def test_cohen_kappa_and_agreement():
    from evaluation.judge_agreement import agreement, cohen_kappa

    assert cohen_kappa(["correct", "correct", "wrong", "wrong"], ["correct", "wrong", "wrong", "wrong"]) == 0.5
    assert cohen_kappa(["correct"] * 3, ["correct"] * 3) == 1.0
    rows = [{"human_verdict": h, "judge_verdict": j} for h, j in
            [("correct", "correct"), ("partial", "correct"), ("wrong", "wrong"), ("correct", "partial"), ("x", "correct")]]
    result = agreement(rows)
    assert result["pairs"] == 4 and result["exact_agreement"] == 0.5
    assert result["judge_more_lenient"] == 1 and result["judge_stricter"] == 1
    assert result["confusion"]["partial"]["correct"] == 1


def test_export_keeps_only_answered_answerable_rows(tmp_path):
    import json

    from evaluation.judge_agreement import export_rows, read_labels, write_labels

    dataset = {"q1": {"answerable": True, "question": "Q1?", "expected_answer": "A1", "expected_pages": [3]},
               "q2": {"answerable": False, "question": "Q2?"}}
    results = tmp_path / "v2.json"
    results.write_text(json.dumps({"rows": [
        {"id": "q1", "status": "answered", "answer": "A1 [S1]"},
        {"id": "q2", "status": "no_answer", "answer": "I don't have that information"},
    ]}))
    rows = export_rows([results], dataset, n=10)
    assert [(r["key"], r["pdf_pages"], r["judge_verdict"]) for r in rows] == [("v2:q1", "3", "")]
    write_labels(tmp_path / "labels.csv", rows)
    assert read_labels(tmp_path / "labels.csv")[0]["answer"] == "A1 [S1]"


def test_consistency_over_repeated_runs():
    def row(qid, trial, answerable, status, verdict=None):
        return {"setup": "s", "id": qid, "trial": trial, "answerable": answerable, "status": status, "verdict": verdict,
                "prompt_tokens": 10, "completion_tokens": 5, "latency_ms": 100.0, "retrieved_pages": [],
                "cited_pages": [], "expected_pages": []}

    rows = [row("a", 0, True, "answered", "correct"), row("a", 1, True, "answered", "correct"),
            row("b", 0, True, "answered", "correct"), row("b", 1, True, "answered", "partial"),
            row("c", 0, False, "no_answer"), row("c", 1, False, "answered"),
            row("d", 0, True, "answered", "correct"), row("d", 1, True, "error")]  # d: incomplete, left out
    c = ablation.consistency(rows)
    assert c["trials"] == 2 and c["questions"] == 3
    assert c["pass@1"] == round((1 + 0.5 + 0.5) / 3, 4) and c["pass^k"] == round(1 / 3, 4)
    assert c["same_decision_rate"] == 0.75  # c answered once and refused once
    assert ablation.consistency([row("a", 0, True, "answered", "correct")]) is None  # one run: no consistency
    (summary,) = ablation.summarize(rows)
    assert "pass^k" in ablation.markdown_table([summary]) and summary["consistency"]["pass^k"] == round(1 / 3, 4)
    assert ablation.row_key({"setup": "s", "id": "q1"}) == ("s", "q1", 0)  # rows from before --trials existed
