import json
import math

import pytest

from tendergraph.evaluation import metrics as M
from tendergraph.evaluation.dataset import (
    Question,
    SampledPath,
    draft_questions,
    load_questions,
    review_questions,
    sample_paths,
    sample_tables,
    save_questions,
)
from tendergraph.evaluation.judge import HumanLabel, calibrate
from tendergraph.evaluation.report import list_runs, update_readme, write_reports
from tendergraph.evaluation.runner import run_eval
from tests.helpers import FakeLLM
from tests.test_pipeline import llm, retriever  # noqa: F401

R = [["a"], ["b", "c"], ["d"]]


def test_retrieval_metrics():
    assert M.recall_at_k(R, ["a", "c", "x"], 2) == pytest.approx(2 / 3)
    assert M.mrr(R, ["c"]) == 0.5 and M.mrr(R, ["z"]) == 0
    assert M.completeness(R, ["a", "d"], 2) == 0 and M.completeness(R, ["a", "d"], 3) == 1
    assert M.ndcg_at_k([["a"], ["b"]], ["a", "b"], 10) == 1.0
    assert M.ndcg_at_k([["x"], ["a"]], ["a"], 10) == pytest.approx(1 / math.log2(3))
    assert M.ndcg_at_k([["a"], ["a"], ["a"]], ["a"], 10) == 1.0  # repeats earn nothing
    assert math.isnan(M.recall_at_k(R, [], 3))


def test_stats():
    assert M.percentile([1, 2, 3, 4], 50) == 2.5
    assert M.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert M.mean([1, None, float("nan"), 3]) == 2
    assert M.bootstrap_diff_ci([0] * 20, [1] * 20, 1) == (1, 1)


def q(i, **kw):
    d = dict(
        id=f"q{i:03d}",
        doc_ids=["supply"],
        question="liquidated damages delay",
        type="single_hop",
        gold_evidence=["supply::cl_12_1"],
        gold_answer="0.5%",
        reviewed=True,
    )
    return Question(**{**d, **kw})


def test_dataset_rules(tmp_path):
    p = tmp_path / "q.jsonl"
    save_questions(p, [q(1), q(2, reviewed=False)])
    assert [x.id for x in load_questions(p)] == ["q001"]
    save_questions(p, [q(1), q(1)])
    with pytest.raises(ValueError, match="Duplicate"):
        load_questions(p)
    save_questions(p, [q(1, gold_evidence=[])])
    with pytest.raises(ValueError, match="gold_evidence"):
        load_questions(p)


def test_review_flow(tmp_path):
    p = tmp_path / "q.jsonl"
    save_questions(p, [q(i, reviewed=False) for i in range(1, 6)])
    replies = iter(["a", "e", "new text", "", "", "r", "q"])
    c = review_questions(p, lambda cid: "text", lambda _: next(replies), lambda _: None)
    assert c == {"accepted": 2, "rejected": 1, "skipped": 1}
    left = load_questions(p, reviewed_only=False)
    assert len(left) == 4 and left[1].question == "new text" and not left[3].reviewed


def test_path_sampler_and_draft(retriever):  # noqa: F811
    g, v = retriever.graph, retriever.store
    paths = sample_paths(g, "supply", 3, 1)
    assert paths == sample_paths(g, "supply", 3, 1)
    assert {p.type for p in paths} >= {
        "single_hop",
        "multi_hop_2",
        "multi_hop_3",
        "cross_reference",
    }
    assert all(len(p.clause_ids) == 3 for p in paths if p.type == "multi_hop_3")
    assert sample_tables(v, g, "supply", 3, 1) == [
        SampledPath(doc_id="supply", type="numeric_table", clause_ids=["supply::annex_b"])
    ]
    f = FakeLLM(
        {
            "DraftQuestion": lambda u: {
                "question": "Q",
                "answer": "A",
                "needs_every_clause": "single" in u,
            }
        }
    )
    drafted = draft_questions(f, "m", g, v, paths)
    assert drafted and all(not d.reviewed for d in drafted) and len(drafted) < len(paths)


def test_run_eval_and_report(retriever, settings, tmp_path):  # noqa: F811
    qs = [
        q(1),
        q(
            2,
            type="unanswerable",
            gold_evidence=[],
            answerable=False,
            question="What is the CEO birthday?",
        ),
    ]
    f = llm(
        lambda u: (
            {"answer": "x", "insufficient": True} if "birthday" in u else {"answer": "0.5% [C1]"}
        )
    )
    f.handlers["Judgement"] = lambda u: {"score": 2, "reason": "ok"}
    out = run_eval(qs, settings, retriever, f, out_root=tmp_path / "runs")
    s = json.loads((out / "summary.json").read_text())
    g = s["by_mode"]["graph"]
    assert (
        g["correct"] == 1
        and g["abstention_accuracy"] == 1
        and g["false_refusal_rate"] == 0
        and g["errors"] == 0
    )
    assert g["recall_5"] == 1.0 and (out / "rows.csv").exists()
    assert "Main comparison" in write_reports(tmp_path / "runs", tmp_path / "rep")[0].read_text()
    readme = tmp_path / "README.md"
    readme.write_text("a <!-- results:start -->old<!-- results:end --> b")
    assert (
        update_readme(readme, list_runs(tmp_path / "runs")[0]) and "old" not in readme.read_text()
    )


def test_readme_refuses_unreviewed(retriever, settings, tmp_path):  # noqa: F811
    run_eval([q(1, reviewed=False)], settings, retriever, None, out_root=tmp_path / "runs")
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->x<!-- results:end -->")
    assert not update_readme(readme, list_runs(tmp_path / "runs")[0])


def test_llm_failure_recorded_not_scored(retriever, settings, tmp_path):  # noqa: F811
    def boom(u):
        raise RuntimeError("down")

    out = run_eval([q(1)], settings, retriever, llm(boom), out_root=tmp_path / "runs")
    g = json.loads((out / "summary.json").read_text())["by_mode"]["graph"]
    assert g["errors"] == 1 and g["correct"] is None


def test_calibration():
    rows = [(2, 2), (0, 0), (2, 0), (0, None)]
    labels = [
        HumanLabel(question_id=str(i), question="q", gold_answer="g", answer=str(a), human_score=h)
        for i, (a, h) in enumerate(rows)
    ]
    f = FakeLLM({"Judgement": lambda u: {"score": 2 if "<answer>2" in u else 0}})
    c = calibrate(f, "m", labels)
    assert c.n == 3 and c.accuracy == pytest.approx(2 / 3) and len(c.disagreements) == 1
    with pytest.raises(ValueError):
        calibrate(f, "m", [])


def test_degraded_graph_aborts_benchmark(retriever, settings, tmp_path):  # noqa: F811
    retriever.graph = None
    with pytest.raises(RuntimeError, match="degraded"):
        run_eval([q(1)], settings, retriever, None, out_root=tmp_path / "runs")


def test_ai_checked_questions_are_labelled(retriever, settings, tmp_path):  # noqa: F811
    p = tmp_path / "q.jsonl"
    save_questions(p, [q(1, reviewed=False, ai_checked=True), q(2, reviewed=False)])
    assert load_questions(p) == []
    qs = load_questions(p, allow_ai_checked=True)
    assert [x.id for x in qs] == ["q001"]
    run_eval(qs, settings, retriever, None, out_root=tmp_path / "runs")
    s = list_runs(tmp_path / "runs")[0]
    assert s["ai_checked_questions"] == 1 and s["unreviewed_questions"] == 0
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->x<!-- results:end -->")
    assert update_readme(readme, s)
    text = readme.read_text()
    assert "Not a human-reviewed benchmark" in text and "checked by an AI assistant" in text


def test_runs_with_failed_answers_stay_out_of_readme(retriever, settings, tmp_path):  # noqa: F811
    p = tmp_path / "q.jsonl"
    save_questions(p, [q(1)])
    run_eval(load_questions(p), settings, retriever, None, out_root=tmp_path / "runs")
    s = list_runs(tmp_path / "runs")[0]
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->x<!-- results:end -->")
    assert not update_readme(readme, {**s, "generation_errors": 3})
    assert update_readme(readme, s)


def test_quota_errors_stop_the_run(retriever, settings, tmp_path, monkeypatch):  # noqa: F811
    from tendergraph.evaluation import runner

    def fail(row, *a, **k):
        row.error = "LLMError: LLM request failed: RateLimitError"

    monkeypatch.setattr(runner, "add_generation", fail)
    monkeypatch.setattr(runner, "QueryPipeline", lambda *a, **k: object())
    with pytest.raises(RuntimeError, match="quota"):
        run_eval([q(1)], settings, retriever, object(), out_root=tmp_path / "runs")
