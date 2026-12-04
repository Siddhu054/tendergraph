"""Render evaluation runs as Markdown. Every number is read from a run's summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NAMES = {
    "vector": "vector",
    "hybrid": "hybrid",
    "hybrid_rerank": "hybrid + rerank",
    "graph": "**graph**",
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Summaries, newest first."""
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(runs_dir.glob("*/summary.json"), reverse=True)
    ]


def load_rows(runs_dir: Path, run_id: str) -> list[dict[str, Any]]:
    path = runs_dir / run_id / "rows.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def num(v: float | None, fmt: str = "{:.3f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def review_status(summary: dict[str, Any]) -> str:
    n = summary["questions"]
    ai = summary.get("ai_checked_questions", 0)
    raw = summary["unreviewed_questions"]
    parts = [f"{n - ai - raw} human-reviewed"]
    if ai:
        parts.append(f"{ai} checked by an AI assistant, not by a person")
    if raw:
        parts.append(f"{raw} unchecked")
    return ", ".join(parts)


def results_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Mode | Recall@5 | Evidence completeness (multi-hop) | Answer correctness | "
        "Abstention acc. | p50 retrieval | p50 end-to-end | Cost/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, a in summary["by_mode"].items():
        lines.append(
            f"| {NAMES.get(mode, mode)} | {pct(a['recall_5'])} "
            f"| {pct(a['multi_hop_completeness'])} "
            f"| {pct(a['correct'])} | {pct(a['abstention_accuracy'])} "
            f"| {num(a['retrieval_p50_ms'], '{:.0f} ms')} "
            f"| {num(a['latency_p50_ms'], '{:.0f} ms')} "
            f"| {num(a['cost_usd'], '${:.4f}')} |"
        )
    return "\n".join(lines)


def type_table(summary: dict[str, Any], metric: str = "completeness_8") -> str:
    modes = list(summary["by_mode"])
    lines = [
        "| Question type | n | " + " | ".join(NAMES.get(m, m) for m in modes) + " |",
        "|---" * (len(modes) + 2) + "|",
    ]
    for t, per in summary["by_type"].items():
        cells = [pct(per[m][metric]) for m in modes]
        lines.append(f"| {t} | {per[modes[0]]['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    c = summary["config"]
    parts = [
        f"# Evaluation run {summary['run_id']}",
        f"{summary['questions']} questions: {review_status(summary)}. "
        f"Embedder `{c['embedding_model']}`, reranker `{c['reranker_model']}`, "
        f"chunking `{c['chunk_strategy']}`, hops {c['graph_expand_hops']}, seed {c['seed']}.",
    ]
    if summary["note"]:
        parts.append(f"> {summary['note']}")
    if not summary["generation_evaluated"]:
        parts.append("> Retrieval only: no LLM was configured, so generation columns are n/a.")
    if summary.get("generation_errors"):
        parts.append(
            f"> {summary['generation_errors']} answer rows failed (see failures below); "
            "answer columns cover only the rows that succeeded."
        )
    parts += ["## Main comparison", results_table(summary)]
    parts += ["## Evidence completeness@8 by question type", type_table(summary)]
    parts += ["## Recall@5 by question type", type_table(summary, "recall_5")]
    parts.append("## Completeness difference (paired bootstrap, 95% CI)")
    for name, d in summary["completeness_diff"].items():
        if d["mean"] is None or d["ci95"] is None:
            continue
        lo, hi = d["ci95"]
        parts.append(
            f"- {name}: {100 * d['mean']:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}], n={d['n']}"
        )
    fails = [
        r
        for r in rows
        if r["mode"] == "graph"
        and (
            r["completeness_8"] == 0
            or (r["correct"] is not None and r["correct"] < 1)
            or r["error"]
        )
    ]
    parts.append(f"## Graph-mode failures ({len(fails)})")
    for r in fails[:30]:
        why = r["error"] or r["judge_reason"] or "gold evidence not fully retrieved"
        parts.append(f"- `{r['question_id']}` ({r['type']}): {why}")
    return "\n\n".join(parts) + "\n"


def write_reports(runs_dir: Path, reports_dir: Path) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for s in list_runs(runs_dir):
        path = reports_dir / f"{s['run_id']}.md"
        path.write_text(render(s, load_rows(runs_dir, s["run_id"])), encoding="utf-8")
        out.append(path)
    return out


def update_readme(readme: Path, summary: dict[str, Any]) -> bool:
    """Replace the README results block.

    Refused for smoke runs, runs with unchecked questions and runs where answers failed."""
    if (
        summary["label"] != "main"
        or summary["unreviewed_questions"]
        or summary.get("generation_errors")
    ):
        return False
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    warning = (
        "> **Not a human-reviewed benchmark.** An AI assistant drafted and checked these "
        "questions; read the numbers as indicative.\n\n"
        if summary.get("ai_checked_questions")
        else ""
    )
    body = (
        f"\nRun `{summary['run_id']}`, {summary['questions']} questions "
        f"({review_status(summary)}).\n\n{warning}"
        f"{results_table(summary)}\n\nEvidence completeness@8 by question type:\n\n"
        f"{type_table(summary)}\n"
    )
    readme.write_text(head + START + body + END + tail, encoding="utf-8")
    return True
