# Evaluation

## Status

**There are no benchmark results yet.** 52 of the 80+ questions exist. An AI assistant (Claude) drafted them from paths sampled out of the graph, and no person has reviewed them. There are no unanswerable or table questions yet, and no LLM was configured, so nothing about answers has been measured.

A retrieval-only rehearsal was run on these drafts. **Do not quote it.** The questions favour graph mode by construction (see "Known biases").

| Mode | Recall@5 | Multi-hop completeness@8 |
|---|---|---|
| vector | 75.6% | 60.0% |
| hybrid | 77.2% | 57.5% |
| hybrid + rerank | 84.6% | 70.0% |
| graph, 0 hops | 79.8% | 70.0% |
| graph, 2 hops | 85.9% | 87.5% |

What it suggests checking on reviewed questions:

- The gain comes from expansion: with 0 hops graph mode equals hybrid + rerank on completeness.
- `single_hop` was 100% in every mode, so graph adds nothing there.
- On `multi_hop_3`, graph found more complete evidence in the top 8 but had lower Recall@5 than hybrid + rerank (66.7% against 71.4%, n=7).
- Graph minus hybrid + rerank: +13.5 points of completeness over all 52 questions, 95% CI +1.9 to +26.9. The sample is small.

The latencies in that run (60 to 75 s for reranked modes) were taken with heavy unrelated load and little free memory, so they say nothing about the system. Not run: hops 1 and 3, references only, no path weight, no reranker, chunking and embedding ablations, calibration, error analysis.

Reports: `eval/reports/`. `make eval-smoke` is a regression gate on synthetic fixtures; its numbers are not results either.

## Steps

1. `make ingest index build-graph`
2. `tendergraph draft --per-type 3` samples graph paths and drafts questions with the answer model (`--paths-only` needs no LLM).
3. `tendergraph review` shows each question with its evidence. Accept, edit or reject. Reject any question that one clause can answer unless it is `single_hop`.
4. Add about 15 unanswerable questions by hand to `eval/questions.jsonl`:
   `{"id":"q901","doc_ids":["..."],"question":"...","type":"unanswerable","gold_evidence":[],"answerable":false,"reviewed":true}`
5. `make eval`, then `tendergraph export-labels <run_id>`, fill in `human_score` (0, 1, 2), then `tendergraph calibrate`. Fix the judge prompt if kappa is low.
6. `tendergraph ablate` for hops 0-3, references only, no path weight, no reranker.
7. `make report` writes `eval/reports/` and fills the README table. It refuses runs with unreviewed questions.

Chunking and embedding ablations need their own index:

```
CHUNK_STRATEGY=fixed QDRANT_COLLECTION=fixed GRAPH_DATABASE=tg_fixed make index build-graph
CHUNK_STRATEGY=fixed QDRANT_COLLECTION=fixed GRAPH_DATABASE=tg_fixed python -m tendergraph.cli eval --label fixed
```

With `GRAPH_BACKEND=memory`, set `DATA_DIR` to a copy of `data/` instead of changing `GRAPH_DATABASE`.

## Metrics

Gold evidence is a list of clause ids. Retrieval metrics use each mode's top 10 chunks: Recall@3/5/10, MRR, nDCG@10 (a clause counts once), and completeness@8 (all gold clauses in the top 8). Multi-hop completeness averages `multi_hop_2`, `multi_hop_3` and `cross_reference`. Differences to graph mode have a paired bootstrap 95% interval.

Correctness is the judge score divided by 2; abstaining on an answerable question scores 0. Faithfulness is the pipeline's own verifier on shown answers, so it is optimistic: failing answers are withheld. Latency excludes questions that used cached LLM replies.

## Known biases

- Questions drafted from graph paths favour graph retrieval, because the graph contains the link by construction. Write some multi-hop questions from the documents without looking at the graph and report them separately.
- The corpus is mostly World Bank standard documents, many of which share text. Results may not carry over to other issuers.
