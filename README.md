# TenderGraph

Question answering over long tender documents that follows cross-references between clauses, with a benchmark that compares graph retrieval against vector, hybrid and reranked search.

![Compare view](docs/images/compare.png)

Screen recording: [docs/images/demo.webm](docs/images/demo.webm). It shows retrieval only, because no LLM was configured.

## Problem

Tender answers are spread out. "If delivery is delayed, what penalty applies, what is its cap, and which annex sets the delivery dates?" needs the penalty clause, the clause that caps it, and an annex that is only a table. The annex shares almost no words with the question, so similarity search misses it. The clauses do name each other ("subject to Clause 12.3", "fixed in Annex B"). TenderGraph stores those links and walks them.

On the synthetic test tender, with the real embedding and reranking models, graph mode puts the penalty clause, the cap clause and the annex in the top five for this question. Vector, hybrid and reranked search do not return the annex in the top eight.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
  D[PDF / DOCX] --> I[Parse + safety screen] --> C[Clause chunks]
  C --> Q[(Qdrant dense + BM25)]
  C --> G[(Clause graph)]
  U[Question] --> R[Retrieve: 4 modes] --> N[Cited answer] --> V[Verify or abstain]
  Q --> R
  G --> R
```

## Results

<!-- results:start -->
No benchmark has been run yet. This table is filled only by `make report`, from runs on human-reviewed questions.

| Mode | Recall@5 | Evidence completeness (multi-hop) | Answer correctness | Abstention acc. | p50 latency | Cost/query |
|---|---|---|---|---|---|---|
| vector | | | | | | |
| hybrid | | | | | | |
| hybrid + rerank | | | | | | |
| **graph** | | | | | | |
<!-- results:end -->

A rehearsal on unreviewed draft questions is described in [docs/EVALUATION.md](docs/EVALUATION.md); it is not a result.

Where graph helps and where it does not, and the failure analysis, will be written from that run.

## Setup

```
cp .env.example .env        # set the LLM models, key and GRAPH_PASSWORD; keep comments on their own lines
make up                     # UI on http://localhost:5173
```

Without Docker (embedded Qdrant, in-memory graph):

```
make setup
printf 'QDRANT_URL=local\nGRAPH_BACKEND=memory\n' > .env
make serve
cd frontend && npm install && npm run dev
```

On Windows without `make`, run the commands in the [Makefile](Makefile) directly. Without an LLM, retrieval, the graph and the Compare view work; answers do not.

## Reproduce the benchmark

```
python scripts/collect_public_tenders.py 34
make ingest index build-graph
make eval report
```

The question set must be drafted and reviewed first: [docs/EVALUATION.md](docs/EVALUATION.md). `make test` runs offline; `pytest -m models` uses the real models; `make eval-smoke` is the CI gate.

## Limitations

- The Neo4j store and LLM entity extraction have not been run live. Docker Compose and ArcadeDB were tested on one document, not the full corpus. See [docs/DECISIONS.md](docs/DECISIONS.md).
- Docker needs about 3 GB of memory for the API (PyTorch and two models) plus ArcadeDB; with Docker Desktop's 2 GB default, a second model load gets the API killed. On CPU a cold graph query takes tens of seconds.
- Cross-reference resolution depends on clause numbering. Documents that restart numbering in every section resolve some references to the wrong clause.
- The embedded stores allow one process at a time, so stop the API before using the CLI.
- DOCX files have no real page numbers; provenance uses explicit page breaks.

## Corpus

34 public documents, 6,236 pages. The graph, built without an LLM, has 15,307 nodes and 60,600 edges. 11,504 of 11,939 detected cross-references (96.4%) resolve to a target in the document; the targets were checked by sampling, not measured.

## Data

Only public documents: World Bank bidding documents listed with their URLs in [data/sources.csv](data/sources.csv). The files are not committed. Test fixtures are synthetic.
