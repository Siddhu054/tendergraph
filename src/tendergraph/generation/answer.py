"""Context assembly and cited answer generation."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from tendergraph.chunking.models import count_tokens
from tendergraph.generation.prompts import ABSTENTION, ANSWER_SYSTEM, answer_user_prompt, sanitize
from tendergraph.interfaces import LLMClient, LLMUsage
from tendergraph.models import Evidence, PathStep


class GeneratedAnswer(BaseModel):
    answer: str
    reasoning_steps: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    insufficient: bool = False


class ContextBlock(BaseModel):
    cite_id: str
    evidence: Evidence

    def render(self) -> str:
        e = self.evidence
        pages = f"{e.page}" if e.page_end <= e.page else f"{e.page}-{e.page_end}"
        head = sanitize(" > ".join(e.heading_path)).replace('"', "'")
        return (
            f'<block id="{self.cite_id}" document="{e.doc_id}" page="{pages}" section="{head}">\n'
            f"{sanitize(e.text)}\n</block>"
        )


class Citation(BaseModel):
    cite_id: str
    chunk_id: str
    doc_id: str
    clause_id: str
    page: int
    page_end: int
    heading_path: list[str]
    text: str
    path: list[PathStep] = Field(default_factory=list)


def assemble_context(evidence: list[Evidence], budget: int) -> list[ContextBlock]:
    """Pick the best evidence within budget, then order it by document position.

    Suspicious chunks never enter the context.
    """
    chosen: list[Evidence] = []
    used = 0
    for e in sorted(evidence, key=lambda e: -e.score):
        if e.suspicious:
            continue
        n = count_tokens(e.text) + count_tokens(" ".join(e.heading_path)) + 30
        if used + n > budget:
            continue
        chosen.append(e)
        used += n
    # Chunks of a clause are contiguous in document order, so this also groups by clause.
    chosen.sort(key=lambda e: (e.doc_id, e.order))
    return [ContextBlock(cite_id=f"C{i}", evidence=e) for i, e in enumerate(chosen, 1)]


def render_context(blocks: list[ContextBlock]) -> str:
    return "\n".join(b.render() for b in blocks)


def cited_ids(answer: str) -> list[str]:
    """Citation ids in order of appearance; accepts [C1], [C1, C2] and [C1][C2]."""
    out: list[str] = []
    for group in re.findall(r"\[((?:\s*C\d+\s*[,;]?)+)\]", answer):
        out.extend(re.findall(r"C\d+", group))
    return list(dict.fromkeys(out))


def generate_answer(
    llm: LLMClient, model: str, question: str, blocks: list[ContextBlock]
) -> tuple[GeneratedAnswer, LLMUsage]:
    if not blocks:
        return GeneratedAnswer(answer=ABSTENTION, insufficient=True), LLMUsage()
    return llm.structured(
        ANSWER_SYSTEM,
        answer_user_prompt(question, render_context(blocks)),
        GeneratedAnswer,
        model,
    )


def resolve_citations(ids: list[str], blocks: list[ContextBlock]) -> list[Citation]:
    by_id = {b.cite_id: b.evidence for b in blocks}
    return [
        Citation(
            cite_id=i,
            chunk_id=by_id[i].chunk_id,
            doc_id=by_id[i].doc_id,
            clause_id=by_id[i].clause_id,
            page=by_id[i].page,
            page_end=by_id[i].page_end or by_id[i].page,
            heading_path=by_id[i].heading_path,
            text=by_id[i].text,
            path=by_id[i].path,
        )
        for i in ids
        if i in by_id
    ]
