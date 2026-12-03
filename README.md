# TenderGraph

Question answering over long tender documents that follows cross-references between clauses, with a benchmark that compares graph retrieval against vector, hybrid and reranked search.

<!-- Add a demo GIF or video link here. -->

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

Where graph helps and where it does not, and the failure analysis, will be written from that run.

## Setup

```
cp .env.example .env        # set the LLM models, key and GRAPH_PASSWORD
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

- The ArcadeDB and Neo4j stores, Docker Compose and the live LLM paths have not been run yet. See [docs/DECISIONS.md](docs/DECISIONS.md).
- Cross-reference resolution depends on clause numbering. Documents that restart numbering in every section resolve some references to the wrong clause.
- The embedded stores allow one process at a time, so stop the API before using the CLI.
- DOCX files have no real page numbers; provenance uses explicit page breaks.

## Data

Only public documents: World Bank bidding documents listed with their URLs in [data/sources.csv](data/sources.csv). The files are not committed. Test fixtures are synthetic.
