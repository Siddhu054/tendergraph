"""Nodes of the query pipeline. Each takes the state and returns a partial update."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from tendergraph.config import Settings
from tendergraph.generation.answer import (
    GeneratedAnswer,
    assemble_context,
    cited_ids,
    generate_answer,
    resolve_citations,
)
from tendergraph.generation.prompts import ABSTENTION, ANALYZE_SYSTEM, sanitize
from tendergraph.generation.verify import (
    Verification,
    check_citations,
    check_groundedness,
    is_abstention,
)
from tendergraph.graph.crossrefs import detect_references
from tendergraph.interfaces import LLMClient, LLMUsage
from tendergraph.pipeline.state import Analysis, QueryState, StepTrace
from tendergraph.retrieval.modes import Retriever

log = logging.getLogger(__name__)


def traced(step: str) -> Callable:
    """Record latency and a small detail dict for each node."""

    def deco(fn: Callable[[Any, QueryState], dict[str, Any]]) -> Callable:
        @wraps(fn)
        def inner(self: Any, state: QueryState) -> dict[str, Any]:
            t = time.perf_counter()
            update = fn(self, state)
            detail = update.pop("_detail", {})
            entry = StepTrace(
                step=step, latency_ms=round((time.perf_counter() - t) * 1000, 1), detail=detail
            )
            return {**update, "trace": [*state.get("trace", []), entry]}

        return inner

    return deco


class PipelineNodes:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient) -> None:
        self.s = settings
        self.retriever = retriever
        self.llm = llm

    def _add(self, state: QueryState, u: LLMUsage) -> LLMUsage:
        total = state.get("usage", LLMUsage()).model_copy()
        total.add(u)
        return total

    def _budget_left(self, state: QueryState) -> int:
        u = state.get("usage", LLMUsage())
        return self.s.max_llm_calls_per_query - u.calls - u.cached_calls

    @traced("analyze")
    def analyze(self, state: QueryState) -> dict[str, Any]:
        question, history = state["question"], state.get("history") or []
        refs = detect_references(question)
        analysis = Analysis(
            question_type="multi_hop" if refs else "single_hop",
            clause_numbers=[r.number for r in refs],
            standalone_question=question,
        )
        usage, warnings = state.get("usage", LLMUsage()), list(state.get("warnings", []))
        # An explicit mode with no history needs no routing decision, so no LLM call is spent.
        if state["requested_mode"] == "auto" or history:
            turns = "\n".join(
                f"{h.get('role', 'user')}: {sanitize(h.get('content', ''))[:500]}"
                for h in history[-6:]
            )
            user = (
                f"Earlier turns:\n{turns or '(none)'}\n\n<question>{sanitize(question)}</question>"
            )
            try:
                analysis, u = self.llm.structured(
                    ANALYZE_SYSTEM, user, Analysis, self.s.llm_provider_model_extract
                )
                usage = self._add(state, u)
            except Exception as exc:  # noqa: BLE001 - routing must not break answering
                log.warning("analyze failed: %s", type(exc).__name__)
                warnings.append("Question analysis failed; default routing used.")
        mode = state["requested_mode"]
        if mode == "auto":
            deep = analysis.question_type == "multi_hop" or bool(refs)
            mode = "graph" if deep else "hybrid_rerank"
        return {
            "analysis": analysis,
            "mode": mode,
            "usage": usage,
            "warnings": warnings,
            "_detail": {"type": analysis.question_type, "mode": mode},
        }

    @traced("retrieve")
    def retrieve(self, state: QueryState) -> dict[str, Any]:
        """Run the selected mode. Graph mode includes the expansion step."""
        attempt = state.get("attempts", 0)
        k = state["top_k"] * (2 if attempt else 1)
        hops = self.s.graph_expand_hops + (1 if attempt else 0)
        question = state["analysis"].standalone_question or state["question"]
        evidence, warns = self.retriever.retrieve(
            question,
            state["mode"],  # type: ignore[arg-type]
            state.get("doc_ids"),
            k,
            hops,
        )
        merged = list(dict.fromkeys([*state.get("warnings", []), *warns]))
        return {
            "evidence": evidence,
            "warnings": merged,
            "_detail": {
                "chunks": len(evidence),
                "from_graph": sum(1 for e in evidence if e.source == "graph"),
                "attempt": attempt + 1,
            },
        }

    @traced("assemble_context")
    def assemble(self, state: QueryState) -> dict[str, Any]:
        blocks = assemble_context(state["evidence"], self.s.context_token_budget)
        return {"blocks": blocks, "_detail": {"blocks": len(blocks)}}

    @traced("generate")
    def generate(self, state: QueryState) -> dict[str, Any]:
        question = state["analysis"].standalone_question or state["question"]
        answer, u = generate_answer(
            self.llm, self.s.llm_provider_model_answer, question, state["blocks"]
        )
        return {"answer": answer, "usage": self._add(state, u)}

    @traced("verify")
    def verify(self, state: QueryState) -> dict[str, Any]:
        answer, blocks = state["answer"], state["blocks"]
        usage, warnings = state.get("usage", LLMUsage()), list(state.get("warnings", []))
        if is_abstention(answer):
            v = Verification(status="abstained", reason="insufficient evidence")
        else:
            v = check_citations(answer, blocks)
            if v.status == "passed" and self.s.verify_groundedness:
                if self._budget_left(state) > 0:
                    v, u = check_groundedness(
                        self.llm, self.s.llm_provider_model_answer, answer, blocks
                    )
                    usage = self._add(state, u)
                else:
                    warnings.append("Groundedness not checked: LLM call budget reached.")
        return {
            "verification": v,
            "usage": usage,
            "warnings": warnings,
            "attempts": state.get("attempts", 0) + 1,
            "_detail": {"status": v.status, "reason": v.reason},
        }

    def should_retry(self, state: QueryState) -> str:
        """Retry once with wider retrieval if there was evidence and budget remains."""
        if state["verification"].status == "passed":
            return "respond"
        can = state["attempts"] <= self.s.max_retries and self._budget_left(state) >= 2
        return "retrieve" if can and state["evidence"] else "respond"

    @traced("respond")
    def respond(self, state: QueryState) -> dict[str, Any]:
        answer, v = state["answer"], state["verification"]
        if v.status != "passed":
            # An answer that fails verification is withheld, never shown as a guess.
            return {
                "answer": GeneratedAnswer(answer=ABSTENTION, insufficient=True),
                "citations": [],
            }
        return {"citations": resolve_citations(cited_ids(answer.answer), state["blocks"])}
