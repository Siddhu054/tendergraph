"""Mode 1: dense search only."""

from __future__ import annotations

from typing import Literal

from tendergraph.interfaces import VectorStore
from tendergraph.models import Chunk, Evidence

Source = Literal["vector", "bm25", "hybrid", "graph"]


def to_evidence(chunk: Chunk, score: float, source: Source) -> Evidence:
    return Evidence(
        chunk_id=chunk.chunk_id,
        text="\n".join(p for p in (chunk.summary, chunk.text) if p),
        doc_id=chunk.doc_id,
        clause_id=chunk.clause_id,
        page=chunk.page_start,
        page_end=chunk.page_end,
        score=score,
        source=source,
        heading_path=chunk.heading_path,
        order=chunk.order,
        chunk_type=chunk.chunk_type,
        suspicious=chunk.suspicious,
        covers=chunk.covers,
    )


def vector_search(
    store: VectorStore, query: str, k: int, doc_ids: list[str] | None = None
) -> list[Evidence]:
    return [to_evidence(s.chunk, s.score, "vector") for s in store.search_dense(query, k, doc_ids)]
