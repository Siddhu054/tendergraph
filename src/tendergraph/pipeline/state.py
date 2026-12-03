"""State carried through the LangGraph query pipeline."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from tendergraph.generation.answer import Citation, ContextBlock, GeneratedAnswer
from tendergraph.generation.verify import Verification
from tendergraph.interfaces import LLMUsage
from tendergraph.models import Evidence

QuestionType = Literal["single_hop", "multi_hop", "definition", "numeric", "unanswerable_candidate"]


class Analysis(BaseModel):
    question_type: QuestionType = "single_hop"
    clause_numbers: list[str] = Field(default_factory=list)
    annexes: list[str] = Field(default_factory=list)
    terms: list[str] = Field(default_factory=list)
    standalone_question: str = ""


class StepTrace(BaseModel):
    step: str
    latency_ms: float
    detail: dict[str, Any] = Field(default_factory=dict)


class QueryState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    requested_mode: str
    mode: str
    doc_ids: list[str] | None
    top_k: int
    analysis: Analysis
    evidence: list[Evidence]
    blocks: list[ContextBlock]
    answer: GeneratedAnswer
    citations: list[Citation]
    verification: Verification
    usage: LLMUsage
    attempts: int
    warnings: list[str]
    trace: list[StepTrace]


class QueryResult(BaseModel):
    question: str
    mode: str
    answer: str
    reasoning_steps: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    verification: Verification | None = None
    analysis: Analysis | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    warnings: list[str] = Field(default_factory=list)
    trace: list[StepTrace] = Field(default_factory=list)
    latency_ms: float = 0.0
