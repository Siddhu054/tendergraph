# Decisions and deviations

The technology choices in section 3 of the spec are unchanged. This file records how they were applied and where the implementation differs from the letter of the spec.

| Topic | Decision | Why |
|---|---|---|
| Default models | `bge-small-en-v1.5` and `bge-reranker-base` | The spec's CPU-only default. Set `EMBEDDING_MODEL` / `RERANKER_MODEL` for bge-m3 / v2-m3. |
| Graph store | ArcadeDB is the default; Neo4j shares the same openCypher code; `memory` is NetworkX persisted to JSON | `memory` needs no server. ArcadeDB passes the live parity test against the in-memory store; **Neo4j has not been run against a live server** (see "Not verified"). |
| Qdrant | `QDRANT_URL=local` runs Qdrant embedded, without a server | Same client and hybrid search. Not for production sizes. |
| Properties in Cypher stores | Full properties are kept as `props_json`; lookup fields are separate | Identical behaviour on both databases. A text-to-Cypher stretch goal would need them unpacked. |
| `expand` pipeline node | Expansion happens inside the retriever, not as a separate LangGraph node | The benchmark and the pipeline then use exactly the same retrieval code. |
| Graph ranking | Expanded chunks inherit part of the reranker score of the seed that led to them (`GRAPH_PATH_WEIGHT=0.3`) | A referenced annex rarely resembles the question, so a pure cross-encoder discards it. `0` gives the spec's plain rerank and is an ablation. |
| Links between seeds | A seed that another seed refers to also inherits score | Otherwise a weakly ranked seed is worse off than a chunk that was not retrieved at all. |
| Definition hubs | Expansion does not leave a definition towards every clause that uses the term, unless the question named it | Common terms such as "Contract" connect most of a document. |
| `NEXT` and `CONTAINS` | Not walked by default (`CONTAINS` only opens a heading that has no text) | Weak evidence; available through `GRAPH_EDGE_TYPES`. |
| `HAS_AMOUNT` | Falls back to Clause -> Amount when no penalty quotes the figure | Keeps the amount instead of dropping it. |
| Extraction checks | Figures must also appear in the clause, not only the quote | A fuzzy quote match must not turn 5% into 50%. |
| `analyze` node | Calls an LLM only for `mode=auto` or when there is history | An explicit mode needs no routing decision. |
| Fixed-size chunks | Record every clause they cover | Gold evidence is by clause; this keeps the chunking ablation fair. |
| Clause numbers | Repeated numbers get a suffix (`cl_1_1__2`); numbers inside an annex are scoped to it | Bidding documents restart numbering in every section. |
| Corpus source | World Bank Documents & Reports API | UK Contracts Finder lists documents but answers automated downloads with 403, which was respected. |
| Corpus parsing | The 34-document index was parsed with PyMuPDF (`USE_DOCLING=false`) and OCR fallback | Docling needs hours for 6,236 pages on this CPU. It is tested on the fixtures and remains the default. |
| Section headings | Running headers, section lists and announced sections are filtered | On real documents they split clauses and captured the text that followed. |
| LiteLLM | 1.82.7 and 1.82.8 are excluded | Compromised releases. |

## Not verified

- The Neo4j store: never run against a live server.
- Docker: images build, and with Qdrant and ArcadeDB as servers a 212-page tender was uploaded, parsed, indexed and graphed, and retrieval returned the right clause. The full 34-document corpus was not ingested into Docker. ArcadeDB passed `TG_TEST_ARCADE_URL=... TG_TEST_ARCADE_PASSWORD=... pytest -m services`.
- Live LLM: answers and judging have run with Gemini (`gemini-3.5-flash-lite`). LLM entity extraction and table summaries have not run on the corpus; the free-tier daily quota ran out first.
- ClamAV scanning and RAGAS / Langfuse (optional in the spec): ClamAV is implemented but untested; the other two are not integrated.
