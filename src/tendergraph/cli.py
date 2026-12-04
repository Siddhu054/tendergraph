"""Command line entry point: `tendergraph <command>` or `python -m tendergraph.cli`."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

from tendergraph.config import Settings, get_settings
from tendergraph.evaluation.dataset import (
    draft_questions,
    load_questions,
    review_questions,
    sample_paths,
    sample_tables,
    save_questions,
)
from tendergraph.evaluation.judge import HumanLabel, calibrate, load_labels
from tendergraph.evaluation.report import (
    list_runs,
    load_rows,
    results_table,
    update_readme,
    write_reports,
)
from tendergraph.evaluation.runner import run_eval
from tendergraph.factory import App
from tendergraph.ingestion.pipeline import SUPPORTED, ingest_file, load_processed
from tendergraph.retrieval.modes import Retriever

SMOKE_QUESTIONS = Path("eval/smoke_questions.jsonl")
SMOKE_MIN_RECALL = 0.85


def cmd_ingest(app: App, a: argparse.Namespace) -> int:
    """Parse and screen documents."""
    root = Path(a.path)
    files = (
        [root]
        if root.is_file()
        else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    )
    done = set() if a.force else {d.filename for d in load_processed(app.settings)}
    failed = 0
    for f in files:
        if f.name in done:
            continue
        try:
            doc = ingest_file(f, app.settings)
            routes = ",".join(sorted({q.route for q in doc.quality_report}))
            print(
                f"{doc.doc_id}: {len(doc.pages)} pages via {routes}, "
                f"{len(doc.safety_report)} flagged",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - report and continue with the next file
            failed += 1
            print(f"FAILED {f.name}: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def cmd_index(app: App, a: argparse.Namespace) -> int:
    """Chunk and index processed documents."""
    for doc in load_processed(app.settings):
        print(f"{doc.doc_id}: {len(app.index_document(doc))} chunks", flush=True)
    return 0


def cmd_build_graph(app: App, a: argparse.Namespace) -> int:
    """Build the knowledge graph."""
    if not app.has_extract_llm:
        print("No extraction model set: structure, cross-references and definitions only.")
    found = resolved = 0
    reports = []
    for doc in load_processed(app.settings):
        r = app.build_graph(doc, app.chunk(doc))
        found, resolved = found + r.references_found, resolved + r.references_resolved
        reports.append(r.model_dump())
        print(
            f"{doc.doc_id}: {r.nodes} nodes, {r.edges} edges, "
            f"{r.references_resolved}/{r.references_found} refs",
            flush=True,
        )
    path = app.settings.state_dir / "graph_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reports, indent=1), encoding="utf-8")
    print(f"References resolved: {resolved}/{found}. Unresolved ones are listed in {path}")
    print(json.dumps(app.graph.stats(), indent=1))
    return 0


def cmd_query(app: App, a: argparse.Namespace) -> int:
    """Ask one question."""
    if not app.has_answer_llm:
        mode: Any = "graph" if a.mode == "auto" else a.mode
        ev, warns = app.retriever().retrieve(a.question, mode)
        for w in [*warns, "No answer model configured: showing evidence only."]:
            print("!", w)
        for e in ev:
            print(f"{e.score:.3f} p.{e.page} {e.clause_id} [{e.source}] {e.text[:110]!r}")
        return 0
    r = app.pipeline().run(a.question, a.mode)
    print(r.answer)
    for c in r.citations:
        print(f"  [{c.cite_id}] {c.doc_id} p.{c.page} {' > '.join(c.heading_path)}")
    return 0


def cmd_draft(app: App, a: argparse.Namespace) -> int:
    """Draft benchmark questions from sampled graph paths."""
    path = app.settings.eval_dir / "questions.jsonl"
    existing = load_questions(path, reviewed_only=False)
    start = 1 + max((int(q.id[1:]) for q in existing if q.id[1:].isdigit()), default=0)
    paths = []
    docs = load_processed(app.settings)
    seed = app.settings.seed
    for d in docs[: a.docs] if a.docs else docs:
        paths += sample_paths(app.graph, d.doc_id, a.per_type, seed)
        paths += sample_tables(app.vectors, app.graph, d.doc_id, a.per_type, seed)
    if a.paths_only:
        print("\n".join(p.model_dump_json() for p in paths))
        return 0
    model = app.settings.llm_provider_model_answer
    new = draft_questions(app.llm, model, app.graph, app.vectors, paths, start)
    save_questions(path, [*existing, *new])
    print(f"Drafted {len(new)} questions into {path}. Now run `tendergraph review`.")
    print("Write unanswerable ones by hand: answerable=false, gold_evidence=[].")
    return 0


def cmd_review(app: App, a: argparse.Namespace) -> int:
    """Review drafted questions by hand."""

    def show(cid: str) -> str:
        chunks = app.vectors.get(app.graph.get_clause_chunks([cid]))
        return "\n".join(f"(p.{c.page_start}) {c.text}" for c in chunks) or "(no text found)"

    print(review_questions(app.settings.eval_dir / "questions.jsonl", show))
    return 0


def _write_reports(app: App) -> list[Path]:
    return write_reports(app.settings.eval_dir / "runs", app.settings.eval_dir / "reports")


def cmd_eval(app: App, a: argparse.Namespace) -> int:
    """Run the benchmark."""
    path = Path(a.questions) if a.questions else app.settings.eval_dir / "questions.jsonl"
    qs = load_questions(
        path, reviewed_only=not a.include_unreviewed, allow_ai_checked=a.allow_ai_checked
    )
    if not qs:
        print(f"No usable questions in {path}. See docs/EVALUATION.md.", file=sys.stderr)
        return 1
    note = ""
    if any(not q.reviewed and not q.ai_checked for q in qs):
        note = "Contains unchecked questions. Do not report these as results."
    elif any(not q.reviewed for q in qs):
        note = "Questions were checked by an AI assistant, not by a person."
    if app.graph_or_none() is None or app.reranker() is None:
        print("Graph store or reranker unavailable; not benchmarking.", file=sys.stderr)
        return 1
    llm = app.llm if app.has_answer_llm and not a.retrieval_only else None
    out = run_eval(qs, app.settings, app.retriever(), llm, label=a.label, note=note)
    _write_reports(app)
    print(results_table(json.loads((out / "summary.json").read_text(encoding="utf-8"))))
    print(f"\nSaved to {out}")
    return 0


def cmd_ablate(app: App, a: argparse.Namespace) -> int:
    """Run the ablations that need no re-indexing."""
    qs = load_questions(
        app.settings.eval_dir / "questions.jsonl", reviewed_only=not a.include_unreviewed
    )
    llm = app.llm if a.generation and app.has_answer_llm else None
    base = app.retriever()
    variants: list[tuple[str, dict[str, Any]]] = [
        (f"hops{h}", {"graph_expand_hops": h}) for h in (0, 1, 2, 3)
    ]
    variants += [
        ("refs_only", {"graph_edge_types": "REFERENCES"}),
        ("no_path_weight", {"graph_path_weight": 0.0}),
    ]
    for label, upd in variants:
        s = app.settings.model_copy(update=upd)
        r = Retriever(s, base.store, base.reranker, base.graph)
        run_eval(qs, s, r, llm, ("graph",), label=f"ablate_{label}")
    r = Retriever(app.settings, base.store, None, base.graph)
    run_eval(qs, app.settings, r, llm, ("hybrid_rerank", "graph"), label="ablate_no_reranker")
    _write_reports(app)
    return 0


def smoke_app(settings: Settings, tmp: Path) -> App:
    """An isolated app with the synthetic fixtures indexed."""
    s = settings.model_copy(
        update={
            "data_dir": tmp,
            "qdrant_url": "local",
            "qdrant_collection": "smoke",
            "graph_backend": "memory",
            "use_docling": False,
            "use_ocr": False,
            "llm_provider_model_extract": "",
            "llm_provider_model_answer": "",
        }
    )
    app = App(s)
    for name in ("supply", "works"):
        doc = ingest_file(Path(f"tests/fixtures/{name}_tender.pdf"), s, name)
        app.build_graph(doc, app.index_document(doc))
    return app


def cmd_eval_smoke(app: App, a: argparse.Namespace) -> int:
    """Regression gate on synthetic fixtures. Not a benchmark result."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        sm = smoke_app(app.settings, Path(tmp))
        out = run_eval(
            load_questions(SMOKE_QUESTIONS, reviewed_only=False),
            sm.settings,
            sm.retriever(),
            label="smoke",
            out_root=Path(tmp) / "runs",
            note="Synthetic fixtures; regression gate only.",
        )
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        sm.vectors.client.close()
    print(results_table(summary))
    g, v = summary["by_mode"]["graph"], summary["by_mode"]["vector"]
    ok = (
        g["recall_5"] >= SMOKE_MIN_RECALL
        and g["multi_hop_completeness"] >= v["multi_hop_completeness"]
    )
    print(f"SMOKE {'PASS' if ok else 'FAIL'} graph recall@5={g['recall_5']:.3f}")
    return 0 if ok else 1


def cmd_calibrate(app: App, a: argparse.Namespace) -> int:
    """Measure judge agreement with human labels."""
    labels = load_labels(app.settings.eval_dir / "human_labels.jsonl")
    c = calibrate(app.llm, app.settings.judge_model, labels)
    out = app.settings.eval_dir / "reports" / "judge_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(c.model_dump_json(indent=1), encoding="utf-8")
    print(f"n={c.n} accuracy={c.accuracy:.3f} kappa={c.kappa:.3f} binary={c.binary_kappa:.3f}")
    return 0


def cmd_export_labels(app: App, a: argparse.Namespace) -> int:
    """Write answers from a run for hand grading."""
    rows = [
        r
        for r in load_rows(app.settings.eval_dir / "runs", a.run_id)
        if r["answer"] and r["answerable"] and not r["abstained"]
    ]
    random.Random(app.settings.seed).shuffle(rows)
    out = app.settings.eval_dir / "human_labels.jsonl"
    if out.exists() and out.read_text(encoding="utf-8").strip():
        print(f"{out} already has labels; move it away first.", file=sys.stderr)
        return 1
    keys = ("question_id", "mode", "question", "gold_answer", "answer")
    labels = [HumanLabel(**{k: r[k] for k in keys}) for r in rows[: a.n]]
    out.write_text("".join(x.model_dump_json() + "\n" for x in labels), encoding="utf-8")
    print(f"Wrote {len(labels)} answers to {out}; fill in human_score (0, 1 or 2).")
    return 0


def cmd_report(app: App, a: argparse.Namespace) -> int:
    """Write Markdown reports and refresh the README table."""
    for p in _write_reports(app):
        print(p)
    runs = [s for s in list_runs(app.settings.eval_dir / "runs") if s["label"] == "main"]
    if runs:
        ok = update_readme(Path("README.md"), runs[0])
        print(
            "README updated"
            if ok
            else "README not updated (not a main run, unchecked questions, or failed answers)"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tendergraph")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn: Any) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=fn.__doc__)
        sp.set_defaults(fn=fn)
        return sp

    sp = add("ingest", cmd_ingest)
    sp.add_argument("path", nargs="?", default="data/raw")
    sp.add_argument("--force", action="store_true")
    add("index", cmd_index)
    add("build-graph", cmd_build_graph)
    sp = add("query", cmd_query)
    sp.add_argument("question")
    sp.add_argument("--mode", default="auto")
    sp = add("draft", cmd_draft)
    sp.add_argument("--per-type", type=int, default=3)
    sp.add_argument("--docs", type=int, default=0)
    sp.add_argument("--paths-only", action="store_true")
    add("review", cmd_review)
    sp = add("eval", cmd_eval)
    sp.add_argument("--questions")
    sp.add_argument("--label", default="main")
    sp.add_argument("--include-unreviewed", action="store_true")
    sp.add_argument("--allow-ai-checked", action="store_true")
    sp.add_argument("--retrieval-only", action="store_true")
    sp = add("ablate", cmd_ablate)
    sp.add_argument("--generation", action="store_true")
    sp.add_argument("--include-unreviewed", action="store_true")
    add("eval-smoke", cmd_eval_smoke)
    add("calibrate", cmd_calibrate)
    sp = add("export-labels", cmd_export_labels)
    sp.add_argument("run_id")
    sp.add_argument("-n", type=int, default=40)
    add("report", cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.fn(App(get_settings()), args)


if __name__ == "__main__":
    sys.exit(main())
