"""The four retrieval modes behind one entry point."""

from __future__ import annotations

import logging
from typing import Literal, get_args

from tendergraph.config import Settings
from tendergraph.interfaces import GraphStore, Reranker, VectorStore
from tendergraph.models import Evidence
from tendergraph.retrieval.graph_expand import (
    EDGE_WEIGHTS,
    REVERSE_FACTOR,
    Reached,
    chunks_of,
    expand,
    link_question,
)
from tendergraph.retrieval.hybrid import hybrid_search
from tendergraph.retrieval.rerank import rerank
from tendergraph.retrieval.vector import to_evidence, vector_search

log = logging.getLogger(__name__)
Mode = Literal["vector", "hybrid", "hybrid_rerank", "graph"]
MODES: tuple[Mode, ...] = get_args(Mode)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        reranker: Reranker | None = None,
        graph: GraphStore | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.reranker = reranker
        self.graph = graph

    def retrieve(
        self,
        question: str,
        mode: Mode,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        hops: int | None = None,
    ) -> tuple[list[Evidence], list[str]]:
        """Return ranked evidence and any degradation warnings."""
        k = top_k or self.settings.final_top_k
        if mode == "vector":
            return vector_search(self.store, question, k, doc_ids), []
        if mode == "hybrid":
            return self._hybrid(question, k, doc_ids), []
        if mode == "hybrid_rerank":
            return self._hybrid_rerank(question, k, doc_ids)
        if mode == "graph":
            if self.graph is None:
                return self._degrade(question, k, doc_ids)
            try:
                return self._graph(self.graph, question, k, doc_ids, hops)
            except Exception as exc:  # noqa: BLE001 - any graph outage must not break answering
                log.warning("graph retrieval failed: %s: %s", type(exc).__name__, str(exc)[:200])
                return self._degrade(question, k, doc_ids)
        raise ValueError(f"Unknown mode {mode!r}")

    def _hybrid(self, q: str, k: int, doc_ids: list[str] | None) -> list[Evidence]:
        s = self.settings
        return hybrid_search(self.store, q, k, doc_ids, s.dense_top_k, s.sparse_top_k, s.rrf_k)

    def _hybrid_rerank(
        self, q: str, k: int, doc_ids: list[str] | None
    ) -> tuple[list[Evidence], list[str]]:
        if self.reranker is None:
            return self._hybrid(q, k, doc_ids), ["Reranker unavailable; results are not reranked."]
        pool = self._hybrid(q, self.settings.rerank_candidates, doc_ids)
        return rerank(self.reranker, q, pool, k), []

    def _degrade(
        self, q: str, k: int, doc_ids: list[str] | None
    ) -> tuple[list[Evidence], list[str]]:
        ev, warn = self._hybrid_rerank(q, k, doc_ids)
        return ev, ["Graph store unavailable; used hybrid_rerank instead.", *warn]

    def _graph(
        self,
        graph: GraphStore,
        question: str,
        k: int,
        doc_ids: list[str] | None,
        hops: int | None,
    ) -> tuple[list[Evidence], list[str]]:
        s = self.settings
        if hops is not None:
            s = s.model_copy(update={"graph_expand_hops": hops})
        seeds = self._hybrid(question, s.graph_seed_chunks, doc_ids)
        if not seeds:
            return [], []
        # Normalise RRF scores so the best seed is 1.0.
        top = seeds[0].score or 1.0
        seed_scores: dict[str, float] = {}
        for e in seeds:
            for cid in e.clause_ids:
                seed_scores[cid] = max(seed_scores.get(cid, 0.0), e.score / top)
        linked: set[str] = set()
        scope = doc_ids or list(dict.fromkeys(e.doc_id for e in seeds))
        for node in link_question(graph, question, scope):
            linked.add(node.id)
            seed_scores[node.id] = max(seed_scores.get(node.id, 0.0), 0.9)

        reached, cross = expand(graph, seed_scores, s)
        pool = {e.chunk_id: e for e in seeds}
        via: dict[str, Reached] = {}
        nodes = graph.get_nodes(list(reached))
        for nid, chunk_ids in chunks_of(graph, nodes).items():
            r = reached[nid]
            # Plain seeds contribute only their own matching chunk, already in the pool.
            if r.hop == 0 and nid not in linked:
                continue
            for cid in chunk_ids:
                if cid not in pool and (cid not in via or via[cid].score < r.score):
                    via[cid] = r
        ranked = sorted(via, key=lambda c: (-via[c].score, c))[: s.graph_max_nodes]
        for chunk in self.store.get(ranked):
            r = via[chunk.chunk_id]
            pool[chunk.chunk_id] = to_evidence(chunk, r.score, "graph").model_copy(
                update={"hop_distance": r.hop, "path": r.path}
            )
        for cid, e in pool.items():
            links = [cross[c] for c in e.clause_ids if c in cross]
            if links and cid not in via:
                r = max(links, key=lambda x: x.score)
                via[cid] = r
                pool[cid] = e.model_copy(update={"path": r.path})
        return self._rank_graph(question, list(pool.values()), via, k, s)

    def _rank_graph(
        self,
        question: str,
        pool: list[Evidence],
        via: dict[str, Reached],
        k: int,
        s: Settings,
    ) -> tuple[list[Evidence], list[str]]:
        if self.reranker is None:
            pool.sort(key=lambda e: (-e.score, e.chunk_id))
            return pool[:k], ["Reranker unavailable; results are not reranked."]
        scored = rerank(self.reranker, question, pool, len(pool))
        if s.graph_path_weight <= 0:
            return scored[:k], []
        # A referenced clause or annex rarely looks like the question, so a pure cross-encoder
        # drops it. It therefore inherits relevance from the seed that led to it.
        by_clause: dict[str, float] = {}
        for e in scored:
            for cid in e.clause_ids:
                by_clause[cid] = max(by_clause.get(cid, 0.0), e.score)
        w = s.graph_path_weight
        out = []
        for e in scored:
            r = via.get(e.chunk_id)
            if r is None or r.hop == 0:
                out.append(e)
                continue
            # A seed outside the reranked pool is an entity the question named explicitly.
            anchor = by_clause.get(r.seed_id, 0.5)
            inherited = anchor * _path_factor(r, s)
            out.append(
                e.model_copy(update={"score": max(e.score, (1 - w) * e.score + w * inherited)})
            )
        out.sort(key=lambda e: (-e.score, e.chunk_id))
        return out[:k], []


def _path_factor(r: Reached, s: Settings) -> float:
    """decay^hop times edge weights, i.e. the node score with the seed score divided out."""
    f = 1.0
    for step in r.path:
        f *= s.graph_decay * EDGE_WEIGHTS.get(step.edge, 0.5)
        f *= REVERSE_FACTOR if step.reverse else 1.0
    return f
