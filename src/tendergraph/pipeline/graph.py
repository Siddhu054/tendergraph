"""LangGraph definition of the query pipeline."""

from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph

from tendergraph.config import Settings
from tendergraph.interfaces import LLMClient, LLMUsage
from tendergraph.pipeline.nodes import PipelineNodes
from tendergraph.pipeline.state import QueryResult, QueryState
from tendergraph.retrieval.modes import Retriever


class QueryPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient) -> None:
        self.settings = settings
        n = PipelineNodes(settings, retriever, llm)
        g = StateGraph(QueryState)
        g.add_node("analyze", n.analyze)
        g.add_node("retrieve", n.retrieve)
        g.add_node("assemble_context", n.assemble)
        g.add_node("generate", n.generate)
        g.add_node("verify", n.verify)
        g.add_node("respond", n.respond)
        g.add_edge(START, "analyze")
        g.add_edge("analyze", "retrieve")
        g.add_edge("retrieve", "assemble_context")
        g.add_edge("assemble_context", "generate")
        g.add_edge("generate", "verify")
        g.add_conditional_edges(
            "verify", n.should_retry, {"retrieve": "retrieve", "respond": "respond"}
        )
        g.add_edge("respond", END)
        self._app = g.compile()

    def run(
        self,
        question: str,
        mode: str = "auto",
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> QueryResult:
        t = time.perf_counter()
        state = self._app.invoke(
            {
                "question": question,
                "requested_mode": mode,
                "doc_ids": doc_ids,
                "top_k": top_k or self.settings.final_top_k,
                "history": history or [],
                "usage": LLMUsage(),
                "warnings": [],
                "trace": [],
                "attempts": 0,
            }
        )
        a = state["answer"]
        return QueryResult(
            question=question,
            mode=state["mode"],
            answer=a.answer,
            reasoning_steps=a.reasoning_steps,
            confidence=a.confidence,
            abstained=a.insufficient,
            citations=state["citations"],
            evidence=state["evidence"],
            verification=state["verification"],
            analysis=state["analysis"],
            usage=state["usage"],
            warnings=state["warnings"],
            trace=state["trace"],
            latency_ms=round((time.perf_counter() - t) * 1000, 1),
        )
