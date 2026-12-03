"""Question answering."""

from __future__ import annotations

import asyncio
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from tendergraph.api.deps import ApiState, get_state, rate_limit
from tendergraph.llm.client import LLMError
from tendergraph.pipeline.state import QueryResult

router = APIRouter(tags=["query"])


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["auto", "vector", "hybrid", "hybrid_rerank", "graph"] = "auto"
    doc_ids: list[str] | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=30)
    history: list[Turn] = Field(default_factory=list, max_length=20)


def answer(st: ApiState, req: QueryRequest) -> QueryResult:
    if st.app.has_answer_llm:
        return st.app.pipeline().run(
            req.question,
            req.mode,
            req.doc_ids or None,
            req.top_k,
            [t.model_dump() for t in req.history],
        )
    # Without an LLM the endpoint still returns evidence.
    t = time.perf_counter()
    mode: Literal["vector", "hybrid", "hybrid_rerank", "graph"] = (
        "graph" if req.mode == "auto" else req.mode
    )
    ev, warns = st.app.retriever().retrieve(req.question, mode, req.doc_ids or None, req.top_k)
    return QueryResult(
        question=req.question,
        mode=mode,
        answer="",
        evidence=ev,
        warnings=[*warns, "No answer model is configured; showing evidence only."],
        latency_ms=round((time.perf_counter() - t) * 1000, 1),
    )


@router.post("/query", dependencies=[Depends(rate_limit)])
async def query(req: QueryRequest, st: Annotated[ApiState, Depends(get_state)]) -> QueryResult:
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(st.queries, answer, st, req), st.settings.query_timeout_s
        )
    except TimeoutError as exc:
        raise HTTPException(504, "The query took too long.") from exc
    except LLMError as exc:
        raise HTTPException(502, "The language model is unavailable.") from exc
