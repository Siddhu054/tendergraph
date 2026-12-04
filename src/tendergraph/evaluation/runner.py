"""Run the benchmark over all modes and write a reproducible run directory."""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tendergraph.config import Settings
from tendergraph.evaluation import metrics as M
from tendergraph.evaluation.dataset import Question
from tendergraph.evaluation.judge import judge_answer
from tendergraph.interfaces import LLMClient
from tendergraph.pipeline.graph import QueryPipeline
from tendergraph.retrieval.modes import MODES, Retriever

log = logging.getLogger(__name__)
K = 10


class Row(BaseModel):
    question_id: str
    type: str
    mode: str
    answerable: bool
    retrieved: list[list[str]] = Field(default_factory=list)
    recall_3: float | None = None
    recall_5: float | None = None
    recall_10: float | None = None
    mrr: float | None = None
    ndcg_10: float | None = None
    completeness_8: float | None = None
    retrieval_ms: float = 0.0
    retrieval_warnings: list[str] = Field(default_factory=list)
    # Generation (None when run without an LLM)
    question: str = ""
    gold_answer: str = ""
    answer: str | None = None
    abstained: bool | None = None
    correct: float | None = None
    judge_reason: str = ""
    faithfulness: float | None = None
    citation_accuracy: float | None = None
    latency_ms: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None
    cached: bool = False
    error: str = ""


def retrieval_row(q: Question, mode: str, retriever: Retriever) -> Row:
    t = time.perf_counter()
    evidence, warns = retriever.retrieve(q.question, mode, q.doc_ids, K)  # type: ignore[arg-type]
    ms = (time.perf_counter() - t) * 1000
    if any("Graph store unavailable" in w for w in warns):
        # Scoring the fallback as "graph" would silently corrupt the comparison.
        raise RuntimeError(f"{q.id}: graph retrieval degraded; benchmark aborted")
    ranked = [e.clause_ids for e in evidence]
    row = Row(
        question_id=q.id,
        type=q.type,
        mode=mode,
        answerable=q.answerable,
        retrieved=ranked,
        retrieval_ms=round(ms, 1),
        retrieval_warnings=warns,
        question=q.question,
        gold_answer=q.gold_answer,
    )
    if q.answerable:
        g = q.gold_evidence
        row.recall_3, row.recall_5, row.recall_10 = (
            M.recall_at_k(ranked, g, k) for k in (3, 5, 10)
        )
        row.mrr, row.ndcg_10 = M.mrr(ranked, g), M.ndcg_at_k(ranked, g, 10)
        row.completeness_8 = M.completeness(ranked, g, 8)
    return row


def add_generation(
    row: Row, q: Question, pipeline: QueryPipeline, llm: LLMClient, judge_model: str
) -> None:
    try:
        r = pipeline.run(q.question, row.mode, q.doc_ids)
        row.answer, row.abstained = r.answer, r.abstained
        row.latency_ms = r.latency_ms
        row.tokens = r.usage.prompt_tokens + r.usage.completion_tokens
        row.cost_usd = r.usage.cost_usd
        row.cached = r.usage.cached_calls > 0
        if not r.abstained and r.verification:
            row.faithfulness = r.verification.groundedness
        if not q.answerable:
            return
        if r.abstained:
            row.correct, row.judge_reason = 0.0, "abstained"
            return
        cited = {c.clause_id for c in r.citations}
        row.citation_accuracy = len(cited & set(q.gold_evidence)) / len(set(q.gold_evidence))
        j, _ = judge_answer(llm, judge_model, q.question, q.gold_answer, r.answer)
        row.correct, row.judge_reason = j.score / 2, j.reason
    except Exception as exc:  # noqa: BLE001 - record and continue; errors are reported, not hidden
        row.error = f"{type(exc).__name__}: {exc}"[:300]


def summarize(rows: list[Row], seed: int) -> dict[str, Any]:
    """Aggregate by mode, and by mode and question type."""

    def agg(rs: list[Row]) -> dict[str, Any]:
        una = [r for r in rs if not r.answerable and r.abstained is not None]
        ans = [r for r in rs if r.answerable and r.abstained is not None]
        # Cached replies make latency meaningless, so cached runs are excluded from it.
        lat = [r.latency_ms for r in rs if r.latency_ms is not None and not r.cached]
        ret = [r.retrieval_ms for r in rs]
        return {
            "n": len(rs),
            **{
                f: M.mean([getattr(r, f) for r in rs])
                for f in (
                    "recall_3", "recall_5", "recall_10", "mrr", "ndcg_10", "completeness_8",
                    "correct", "faithfulness", "citation_accuracy", "tokens", "cost_usd",
                )
            },
            "abstention_accuracy": M.mean([float(bool(r.abstained)) for r in una]),
            "false_refusal_rate": M.mean([float(bool(r.abstained)) for r in ans]),
            "latency_p50_ms": M.percentile(lat, 50),
            "latency_p95_ms": M.percentile(lat, 95),
            "retrieval_p50_ms": M.percentile(ret, 50),
            "retrieval_p95_ms": M.percentile(ret, 95),
            "errors": sum(bool(r.error) for r in rs),
        }  # fmt: skip

    modes = list(dict.fromkeys(r.mode for r in rows))
    types = sorted({r.type for r in rows})
    multi = {"multi_hop_2", "multi_hop_3", "cross_reference"}
    by_mode = {m: agg([r for r in rows if r.mode == m]) for m in modes}
    for m in modes:
        by_mode[m]["multi_hop_completeness"] = M.mean(
            [r.completeness_8 for r in rows if r.mode == m and r.type in multi]
        )
    diffs = {}
    for base in modes:
        if base == "graph" or "graph" not in modes:
            continue
        pairs = [
            (a.completeness_8, b.completeness_8)
            for a in rows
            if a.mode == base and a.completeness_8 is not None
            for b in rows
            if b.mode == "graph" and b.question_id == a.question_id and b.completeness_8 is not None
        ]
        ci = M.bootstrap_diff_ci([p[0] for p in pairs], [p[1] for p in pairs], seed)
        diffs[f"graph_minus_{base}"] = {
            "mean": M.mean([b - a for a, b in pairs]),
            "ci95": ci,
            "n": len(pairs),
        }
    return {
        "by_mode": by_mode,
        "by_type": {
            t: {m: agg([r for r in rows if r.mode == m and r.type == t]) for m in modes}
            for t in types
        },
        "completeness_diff": diffs,
    }


def run_eval(
    questions: list[Question],
    settings: Settings,
    retriever: Retriever,
    llm: LLMClient | None = None,
    modes: tuple[str, ...] = MODES,
    label: str = "main",
    out_root: Path | None = None,
    note: str = "",
) -> Path:
    """Evaluate every question in every mode. Without an LLM only retrieval is measured."""
    if not questions:
        raise ValueError("No reviewed questions to evaluate.")
    random.seed(settings.seed)
    pipeline = QueryPipeline(settings, retriever, llm) if llm else None
    retriever.retrieve(questions[0].question, "graph", questions[0].doc_ids, K)  # warm models up
    rows: list[Row] = []
    for q in questions:
        for m in modes:
            row = retrieval_row(q, m, retriever)
            if pipeline and llm:
                add_generation(row, q, pipeline, llm, settings.judge_model)
                if "RateLimitError" in row.error:
                    # Finished LLM calls are cached, so a rerun later resumes cheaply.
                    raise RuntimeError(
                        f"LLM quota exhausted at {q.id} ({m}); rerun when the quota resets."
                    )
            rows.append(row)
        log.info("evaluated %s", q.id)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")[:18]
    out = (out_root or settings.eval_dir / "runs") / f"{stamp}_{label}"
    out.mkdir(parents=True)
    keep = {
        "embedding_model", "reranker_model", "chunk_strategy", "chunk_max_tokens", "graph_backend",
        "graph_expand_hops", "graph_decay", "graph_edge_types", "graph_path_weight",
        "graph_seed_chunks", "final_top_k", "rerank_candidates", "seed",
        "llm_provider_model_answer", "llm_provider_model_extract", "llm_provider_model_judge",
    }  # fmt: skip
    summary = {
        "run_id": out.name,
        "label": label,
        "note": note,
        "created": datetime.now(UTC).isoformat(),
        "questions": len(questions),
        "unreviewed_questions": sum(not q.reviewed and not q.ai_checked for q in questions),
        "ai_checked_questions": sum(q.ai_checked and not q.reviewed for q in questions),
        "generation_evaluated": llm is not None,
        "generation_errors": sum(bool(r.error) for r in rows),
        "config": settings.model_dump(include=keep),
        **summarize(rows, settings.seed),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(r.model_dump_json() + "\n" for r in rows)
    with (out / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
        fields = [f for f in Row.model_fields if f not in ("retrieved", "retrieval_warnings")]
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows({k: v for k, v in r.model_dump().items() if k in fields} for r in rows)
    return out
