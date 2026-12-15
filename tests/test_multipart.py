# Multi-part questions: split by rules (or optionally by the LLM), every part gets evidence, the prompt says so.

from __future__ import annotations

import pytest

from app.generation.prompt_builder import parse_sub_questions
from app.orchestration.graph import initial_state
from app.retrieval.query_router import QueryRouter, QueryType, split_multi_part


@pytest.mark.parametrize("query, parts", [
    ("What is an SDD? How is an annotated parse tree built?", ["What is an SDD", "How is an annotated parse tree built"]),
    ("What is a DAG and how is it constructed for a basic block?",
     ["What is a DAG", "how is DAG constructed for a basic block"]),  # "it" resolved so the part stands alone
    ("For the grammar E -> E + T: (a) give the SDD (b) draw the annotated tree for 3+4",
     ["For the grammar E -> E + T: give the SDD", "For the grammar E -> E + T: draw the annotated tree for 3+4"]),
    ("List the semantic checks, and explain how type checking works for arrays",
     ["List the semantic checks", "explain how type checking works for arrays"]),
])
def test_rules_split_multi_part_questions(query, parts):
    assert split_multi_part(query) == parts
    plan = QueryRouter().plan(query)
    assert plan.query_type == QueryType.MULTI_PART and plan.sub_queries == parts
    assert plan.retrieval_queries == [query, *parts]  # the whole question is still searched too


@pytest.mark.parametrize("query", [
    "What is the difference between an SDD and an SDTS?",  # comparison, handled by its own rule
    "Explain synthesized and inherited attributes",
    "What are the widths of int and float?",
    "How does alignment change the total storage of char c; int i; char d; double x;?",
    "What is variance?",
])
def test_single_questions_are_not_split(query):
    assert split_multi_part(query) == [] and QueryRouter().plan(query).query_type != QueryType.MULTI_PART


def test_parse_sub_questions():
    assert parse_sub_questions('<think>x</think>{"sub_questions": ["What is A", "How is B made"]}') == [
        "What is A", "How is B made"]
    assert parse_sub_questions("not json") == [] and parse_sub_questions('{"other": 1}') == []


async def test_each_part_gets_evidence_from_its_own_page(container, pdf_path, fake_llm):
    await container.ingestion.ingest(pdf_path, "statistics.pdf", analyze_images=False)
    state = await container.pipeline.run(initial_state(
        "What is the standard deviation? What does the Central Limit Theorem state?"))
    assert state["plan"].query_type == QueryType.MULTI_PART and state["trace"][0] == "analyze:multi_part"
    assert {1, 2} <= {c.chunk.page for c in state["contexts"]}  # page 1 answers part 1, page 2 part 2
    prompt = fake_llm.calls[-1][-1]["content"]
    assert "This question has several parts" in prompt


async def test_llm_decomposition_splits_what_the_rules_miss(container, pdf_path, fake_llm, monkeypatch):
    await container.ingestion.ingest(pdf_path, "statistics.pdf", analyze_images=False)
    monkeypatch.setattr(container.pipeline.nodes.s, "enable_llm_decomposition", True)
    fake_llm.script = ['{"sub_questions": ["What is the standard deviation", "What does the Central Limit Theorem state"]}']
    query = "I need to know the meaning of standard deviation as well as the statement of the Central Limit Theorem"
    state = await container.pipeline.run(initial_state(query))
    assert state["trace"][0] == "analyze:multi_part(llm)" and len(state["plan"].sub_queries) == 2
    assert {1, 2} <= {c.chunk.page for c in state["contexts"]}
    assert state["usage"].total_tokens >= 240  # decomposition call + answer call are both counted


async def test_llm_decomposition_failure_keeps_the_rule_plan(container, pdf_path, fake_llm, monkeypatch):
    await container.ingestion.ingest(pdf_path, "statistics.pdf", analyze_images=False)
    monkeypatch.setattr(container.pipeline.nodes.s, "enable_llm_decomposition", True)
    fake_llm.script = [ValueError("decomposer down")]
    query = "I need to know the meaning of standard deviation in the context of measures of spread please"
    state = await container.pipeline.run(initial_state(query))
    assert state["trace"][0] == "analyze:simple" and state["status"] in ("answered", "answered_with_warnings")


def test_comparison_across_documents_keeps_each_documents_best_chunk(container):
    from app.ingestion.metadata import Chunk
    from app.retrieval.query_router import QueryPlan
    from app.retrieval.types import ScoredChunk

    def chunk(doc, i, text):
        return ScoredChunk(Chunk(chunk_id=f"{doc}-{i}", document_id=doc, document_name=f"{doc}.pdf", page=i,
                                 chunk_index=i, text=text))

    # report A matches the wording much better, so a plain ranking would fill every slot with it
    candidates = [chunk("A", i, f"revenue growth revenue growth margin note {i}") for i in range(6)]
    candidates.append(chunk("B", 1, "growth was modest this year"))
    plan = QueryPlan(query="Compare revenue growth in report A and report B", query_type=QueryType.COMPARISON,
                     retrieval_queries=["q"], rerank_queries=["revenue growth margin", "revenue growth", "margin"],
                     sub_queries=["revenue growth", "margin"])
    ranked = container.pipeline.nodes.retriever._rerank(plan, candidates)
    top = ranked[: container.settings.final_top_k]
    assert {c.chunk.document_id for c in top} == {"A", "B"}
