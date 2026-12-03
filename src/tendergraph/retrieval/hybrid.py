"""Mode 2: dense + BM25 fused with Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence

from tendergraph.interfaces import VectorStore
from tendergraph.models import Evidence
from tendergraph.retrieval.vector import Source, to_evidence


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """score(d) = sum over rankings of 1 / (k + rank), with rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(
    store: VectorStore,
    query: str,
    k: int,
    doc_ids: list[str] | None = None,
    dense_k: int = 50,
    sparse_k: int = 50,
    rrf_k: int = 60,
) -> list[Evidence]:
    dense = store.search_dense(query, dense_k, doc_ids)
    sparse = store.search_sparse(query, sparse_k, doc_ids)
    chunks = {s.chunk.chunk_id: s.chunk for s in [*dense, *sparse]}
    d_ids = [s.chunk.chunk_id for s in dense]
    s_ids = [s.chunk.chunk_id for s in sparse]
    fused = rrf([d_ids, s_ids], rrf_k)
    in_d, in_s = set(d_ids), set(s_ids)

    def source(cid: str) -> Source:
        return "hybrid" if cid in in_d and cid in in_s else "vector" if cid in in_d else "bm25"

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [to_evidence(chunks[c], s, source(c)) for c, s in ranked]
