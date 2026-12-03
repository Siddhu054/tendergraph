"""Citation and groundedness checks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from tendergraph.generation.answer import ContextBlock, GeneratedAnswer, cited_ids, render_context
from tendergraph.generation.prompts import ABSTENTION, VERIFY_SYSTEM, verify_user_prompt
from tendergraph.interfaces import LLMClient, LLMUsage


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    reason: str = ""


class GroundednessReport(BaseModel):
    claims: list[ClaimCheck]


class Verification(BaseModel):
    status: Literal["passed", "abstained", "failed"]
    reason: str = ""
    invalid_citations: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    groundedness: float | None = None
    groundedness_checked: bool = False


def is_abstention(answer: GeneratedAnswer) -> bool:
    return answer.insufficient or ABSTENTION.lower() in answer.answer.lower()


def check_citations(answer: GeneratedAnswer, blocks: list[ContextBlock]) -> Verification:
    """Deterministic check: something is cited and every cited id is in the context."""
    ids = cited_ids(answer.answer)
    known = {b.cite_id for b in blocks}
    invalid = [i for i in ids if i not in known]
    if not ids:
        return Verification(status="failed", reason="answer has no citations")
    if invalid:
        return Verification(
            status="failed", reason="unknown citation ids", invalid_citations=invalid
        )
    return Verification(status="passed")


def check_groundedness(
    llm: LLMClient, model: str, answer: GeneratedAnswer, blocks: list[ContextBlock]
) -> tuple[Verification, LLMUsage]:
    """LLM check that each sentence is entailed by the blocks it cites."""
    ids = set(cited_ids(answer.answer))
    cited = [b for b in blocks if b.cite_id in ids]
    report, usage = llm.structured(
        VERIFY_SYSTEM,
        verify_user_prompt(answer.answer, render_context(cited)),
        GroundednessReport,
        model,
    )
    bad = [c.claim for c in report.claims if not c.supported]
    n = len(report.claims)
    return (
        Verification(
            status="failed" if bad or n == 0 else "passed",
            reason="unsupported claims" if bad else ("no claims were checked" if n == 0 else ""),
            unsupported_claims=bad,
            groundedness=(n - len(bad)) / n if n else 0.0,
            groundedness_checked=True,
        ),
        usage,
    )
