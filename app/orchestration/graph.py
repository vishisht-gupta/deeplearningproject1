# LangGraph workflow.
#
#     START → analyze → retrieve → grade -+- good --------------> generate -> verify -+- pass -> finalize → END
#                          ^              +- weak/none (≤1×) -> rewrite -+           +- fail (≤1 regen) -> generate
#                          +--------------+------------------------------+           +- fail again -> finalize (annotated)
#                                         +- none after rewrite -> refuse -> finalize
#     generate -(LLM unavailable)-> finalize (extractive fallback, status=degraded)
#
# Retry loops are bounded by MAX_QUERY_REWRITES and MAX_GENERATIONS so a bad
# query cannot burn tokens indefinitely. Set LANGSMITH_TRACING=true and
# LANGSMITH_API_KEY to trace each node in LangSmith.

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.generation.llm_client import LLMUsage

from .nodes import RAGNodes
from .state import RAGState


def build_graph(nodes: RAGNodes):
    graph = StateGraph(RAGState)
    graph.add_node("analyze", nodes.analyze)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("generate", nodes.generate)
    graph.add_node("verify", nodes.verify)
    graph.add_node("refuse", nodes.refuse)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", nodes.route_after_grade, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"}
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges(
        "generate", nodes.route_after_generate, {"verify": "verify", "finalize": "finalize", "refuse": "refuse"}
    )
    graph.add_conditional_edges("verify", nodes.route_after_verify, {"generate": "generate", "finalize": "finalize"})
    graph.add_edge("refuse", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def initial_state(
    query: str,
    *,
    tenant: str = "default",
    session_id: str = "anonymous",
    document_ids: list[str] | None = None,
    history: list[dict] | None = None,
    history_summary: list[str] | None = None,
) -> RAGState:
    return RAGState(
        query=query,
        tenant=tenant,
        session_id=session_id,
        document_ids=document_ids,
        history=history or [],
        history_summary=history_summary or [],
        rewrite_count=0,
        generation_count=0,
        feedback=None,
        llm_failed=False,
        usage=LLMUsage(),
        timings={},
        trace=[],
        error=None,
    )


class RAGPipeline:
    def __init__(self, nodes: RAGNodes) -> None:
        self.nodes = nodes
        self.graph = build_graph(nodes)

    async def run(self, state: RAGState) -> RAGState:
        settings = self.nodes.s
        config = {
            "recursion_limit": 30,
            "run_name": "documind_rag",
            # LangSmith (LANGSMITH_TRACING=true): filter traces by these; the query text is in the trace itself
            "tags": ["documind", f"prompt-{settings.prompt_version}", settings.retrieval_mode],
            "metadata": {"tenant": state.get("tenant"), "llm_model": settings.llm_model,
                         "rerank": settings.rerank_enabled, "chunk_strategy": settings.chunk_strategy},
        }
        return await self.graph.ainvoke(state, config=config)

    async def prepare(self, state: RAGState) -> tuple[RAGState, str]:
        # Run the graph up to generation (used by the streaming endpoint).
        #
        # Returns the state and the next step: "generate" or "refuse".
        state = dict(state)
        state.update(await self.nodes.analyze(state))
        while True:
            state.update(await self.nodes.retrieve(state))
            state.update(await self.nodes.grade(state))
            step = self.nodes.route_after_grade(state)
            if step != "rewrite":
                return state, step
            state.update(await self.nodes.rewrite(state))
