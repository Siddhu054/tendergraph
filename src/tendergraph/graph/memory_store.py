"""NetworkX graph store, optionally persisted to JSON. Used in tests and single-machine runs."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import networkx as nx

from tendergraph.graph.schema import TEXT_NODE_TYPES, node_name
from tendergraph.graph.search import rank_nodes
from tendergraph.models import Edge, Node, SubGraph


class InMemoryGraphStore:
    def __init__(self, path: Path | None = None) -> None:
        self._g = nx.MultiDiGraph()
        self._path = path
        self._lock = threading.RLock()
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self._add([Node(**n) for n in data["nodes"]], [Edge(**e) for e in data["edges"]])

    def _add(self, nodes: list[Node], edges: list[Edge]) -> None:
        for n in nodes:
            self._g.add_node(n.id, node=n)
        for e in edges:
            if e.source in self._g and e.target in self._g:
                self._g.add_edge(e.source, e.target, key=e.type, edge=e)

    def _save(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [d["node"].model_dump() for _, d in self._g.nodes(data=True)],
            "edges": [d["edge"].model_dump() for _, _, d in self._g.edges(data=True)],
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self._path)

    def upsert_nodes(self, nodes: list[Node]) -> None:
        with self._lock:
            self._add(nodes, [])
            self._save()

    def upsert_edges(self, edges: list[Edge]) -> None:
        with self._lock:
            self._add([], edges)
            self._save()

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            gone = [
                i for i, d in self._g.nodes(data=True) if d["node"].props.get("doc_id") == doc_id
            ]
            self._g.remove_nodes_from(gone)
            self._save()

    def get_nodes(self, node_ids: list[str]) -> list[Node]:
        return [self._g.nodes[i]["node"] for i in node_ids if i in self._g]

    def neighbors(
        self, node_ids: list[str], edge_types: list[str] | None, depth: int = 1
    ) -> SubGraph:
        seen = {i for i in node_ids if i in self._g}
        frontier = set(seen)
        edges: dict[tuple[str, str, str], Edge] = {}
        for _ in range(depth):
            nxt: set[str] = set()
            for i in frontier:
                for s, t, k, d in [
                    *self._g.out_edges(i, keys=True, data=True),
                    *self._g.in_edges(i, keys=True, data=True),
                ]:
                    if edge_types and k not in edge_types:
                        continue
                    edges[(s, t, k)] = d["edge"]
                    nxt |= {s, t}
            frontier = nxt - seen
            seen |= nxt
        return SubGraph(nodes=self.get_nodes(sorted(seen)), edges=list(edges.values()))

    def find_nodes(
        self,
        text: str,
        node_types: list[str] | None,
        limit: int,
        doc_ids: list[str] | None = None,
    ) -> list[Node]:
        pool = [
            d["node"]
            for _, d in self._g.nodes(data=True)
            if (not node_types or d["node"].type in node_types)
            and (not doc_ids or d["node"].props.get("doc_id") in doc_ids)
        ]
        return rank_nodes(text, pool, limit)

    def get_clause_chunks(self, clause_ids: list[str]) -> list[str]:
        out: list[str] = []
        for n in self.get_nodes(clause_ids):
            if n.type in TEXT_NODE_TYPES:
                out.extend(n.props.get("chunk_ids") or [])
        return list(dict.fromkeys(out))

    def export_subgraph(self, node_ids: list[str], depth: int) -> dict:
        return subgraph_to_dict(self.neighbors(node_ids, None, depth))

    def stats(self) -> dict[str, dict[str, int]]:
        nodes: dict[str, int] = {}
        edges: dict[str, int] = {}
        for _, d in self._g.nodes(data=True):
            nodes[d["node"].type] = nodes.get(d["node"].type, 0) + 1
        for _, _, k in self._g.edges(keys=True):
            edges[k] = edges.get(k, 0) + 1
        return {"nodes": nodes, "edges": edges}


def subgraph_to_dict(sg: SubGraph) -> dict:
    return {
        "nodes": [
            {"id": n.id, "type": n.type, "label": node_name(n), "props": n.props} for n in sg.nodes
        ],
        "links": [
            {"source": e.source, "target": e.target, "type": e.type, "props": e.props}
            for e in sg.edges
        ],
    }
