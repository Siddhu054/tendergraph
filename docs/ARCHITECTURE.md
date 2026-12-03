# Architecture

```mermaid
flowchart LR
  F[PDF / DOCX] --> P[Parse: Docling, PyMuPDF, OCR] --> S[Quality + safety screen] --> C[Clause chunks]
  C --> Q[(Qdrant: dense + BM25)]
  C --> X[Cross-references + definitions: regex] --> G[(Graph store)]
  C --> E[LLM extraction, quote-validated] --> G
  U[Question] --> A[analyze] --> R[retrieve] --> T[assemble] --> N[generate] --> V[verify]
  V -- failed, once --> R
  V --> O[respond or abstain]
  Q --> R
  G --> R
```

| Package | Responsibility |
|---|---|
| `ingestion` | Parse, score each page, choose a route, flag hidden text and injection |
| `chunking` | Clause numbering, clause-level chunks, fixed-size baseline |
| `indexing` | Embeddings and the Qdrant store |
| `graph` | Schema, cross-references, extraction, entity resolution, stores |
| `retrieval` | The four modes |
| `pipeline`, `generation` | LangGraph pipeline, prompts, citations, verification |
| `evaluation` | Dataset tools, metrics, judge, runner, reports |
| `api`, `frontend` | FastAPI and React |

`interfaces.py` defines `LLMClient`, `Embedder`, `VectorStore`, `GraphStore` and `Reranker`. `factory.py` is the only place that chooses concrete classes.

## Graph mode

1. Ten hybrid seeds, plus nodes the question names (clause numbers, annexes, terms, events).
2. Expand up to `GRAPH_EXPAND_HOPS`: `score = seed_score * decay^hop * product(edge weights)`. Reverse edges count 0.7. Neighbours per node and total nodes are capped.
3. Rerank seeds and expanded chunks. Expanded chunks get `max(own, (1-w)*own + w*anchor*path_factor)`.
4. Each expanded chunk keeps the path that reached it, for citations and the UI.

If the graph store is down, graph mode falls back to `hybrid_rerank` and returns a warning. The benchmark refuses to run in that state.

## Trust boundaries

Document text is untrusted. Flagged chunks are never sent to an LLM, neither in answers nor in extraction. The rest is delimited, its delimiters are escaped, and prompts say to ignore instructions inside. An answer that fails the citation or groundedness check is replaced by an abstention.
