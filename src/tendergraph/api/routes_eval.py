"""Evaluation runs for the dashboard."""

from __future__ import annotations

import logging
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from tendergraph.api.deps import ApiState, get_state, rate_limit
from tendergraph.evaluation.dataset import load_questions
from tendergraph.evaluation.report import list_runs, load_rows, write_reports
from tendergraph.evaluation.runner import run_eval

log = logging.getLogger(__name__)
router = APIRouter(prefix="/eval", tags=["eval"])
State = Annotated[ApiState, Depends(get_state)]


class EvalRequest(BaseModel):
    retrieval_only: bool = False


def _run(st: ApiState, req: EvalRequest) -> None:
    st.eval_status = {"status": "running", "detail": ""}
    try:
        s = st.settings
        llm = st.app.llm if st.app.has_answer_llm and not req.retrieval_only else None
        out = run_eval(
            load_questions(s.eval_dir / "questions.jsonl", allow_ai_checked=True),
            s,
            st.app.retriever(),
            llm,
        )
        write_reports(s.eval_dir / "runs", s.eval_dir / "reports")
        st.eval_status = {"status": "done", "detail": out.name}
    except Exception as exc:  # noqa: BLE001
        log.exception("evaluation failed")
        st.eval_status = {"status": "failed", "detail": type(exc).__name__}


@router.post("/run", status_code=202, dependencies=[Depends(rate_limit)])
def start(st: State, req: EvalRequest | None = None) -> dict:
    if st.eval_status["status"] in ("queued", "running"):
        raise HTTPException(409, "An evaluation is already running.")
    if not load_questions(st.settings.eval_dir / "questions.jsonl", allow_ai_checked=True):
        raise HTTPException(409, "There are no checked benchmark questions yet.")
    if st.app.graph_or_none() is None:
        raise HTTPException(503, "The graph store is unavailable.")
    st.eval_status = {"status": "queued", "detail": ""}
    st.jobs.submit(_run, st, req or EvalRequest())
    return st.eval_status


@router.get("/status")
def status(st: State) -> dict:
    return st.eval_status


@router.get("/runs")
def runs(st: State) -> list[dict]:
    keys = (
        "run_id",
        "label",
        "note",
        "created",
        "questions",
        "unreviewed_questions",
        "ai_checked_questions",
        "generation_evaluated",
    )
    return [{k: s.get(k, 0) for k in keys} for s in list_runs(st.settings.eval_dir / "runs")]


@router.get("/runs/{run_id}")
def run(run_id: str, st: State) -> dict:
    root = st.settings.eval_dir / "runs"
    if (
        not re.fullmatch(r"[A-Za-z0-9_]{1,80}", run_id)
        or not (root / run_id / "summary.json").exists()
    ):
        raise HTTPException(404, "Run not found.")
    summary = next(s for s in list_runs(root) if s["run_id"] == run_id)
    return {"summary": summary, "rows": load_rows(root, run_id)}
