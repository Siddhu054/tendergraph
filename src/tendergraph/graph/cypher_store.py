"""Shared openCypher implementation for ArcadeDB and Neo4j.

Every node has the base label `TGNode`; full properties are kept in `props_json` and the fields
used for lookups (`doc_id`, `kind`, `name`) are stored separately. All values are bound parameters.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from tendergraph.graph.memory_store import subgraph_to_dict
from tendergraph.graph.schema import EDGE_TYPES, NODE_TYPES, TEXT_NODE_TYPES, node_name
from tendergraph.graph.search import rank_nodes, tokens
from tendergraph.models import Edge, Node, SubGraph

BATCH = 200


class CypherGraphStore:
    _NODE_RETURN = "n.id AS id, n.kind AS kind, n.props_json AS props"

    def _read(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _write(self, query: str, params: dict[str, Any]) -> None:
        raise NotImplementedError

    def _merge_nodes_query(self, label: str) -> str:
        raise NotImplementedError

    @staticmethod
    def _label(value: str, allowed: list[str]) -> str:
        """Labels cannot be bound as parameters, so check them against the fixed vocabulary."""
        if value not in allowed:
            raise ValueError(f"Unknown label {value!r}")
        return value

    def upsert_nodes(self, nodes: list[Node]) -> None:
        groups: dict[str, list[Node]] = defaultdict(list)
        for n in nodes:
            groups[self._label(n.type, NODE_TYPES)].append(n)
        for label, items in groups.items():
            rows = [
                {
                    "id": n.id,
                    "doc_id": n.props.get("doc_id", ""),
                    "name": node_name(n).lower(),
                    "props": json.dumps(n.props),
                }
                for n in items
            ]
            for i in range(0, len(rows), BATCH):
                self._write(self._merge_nodes_query(label), {"rows": rows[i : i + BATCH]})

    def upsert_edges(self, edges: list[Edge]) -> None:
        groups: dict[str, list[Edge]] = defaultdict(list)
        for e in edges:
            groups[self._label(e.type, EDGE_TYPES)].append(e)
        for label, items in groups.items():
            rows = [{"s": e.source, "t": e.target, "props": json.dumps(e.props)} for e in items]
            for i in range(0, len(rows), BATCH):
                self._write(
                    "UNWIND $rows AS r MATCH (a:TGNode {id: r.s}) MATCH (b:TGNode {id: r.t}) "
                    f"MERGE (a)-[e:{label}]->(b) SET e.props_json = r.props",
                    {"rows": rows[i : i + BATCH]},
                )

    def delete_doc(self, doc_id: str) -> None:
        self._write("MATCH (n:TGNode {doc_id: $doc}) DETACH DELETE n", {"doc": doc_id})

    @staticmethod
    def _to_node(row: dict[str, Any]) -> Node:
        return Node(id=row["id"], type=row["kind"], props=json.loads(row["props"] or "{}"))

    def get_nodes(self, node_ids: list[str]) -> list[Node]:
        if not node_ids:
            return []
        rows = self._read(
            f"MATCH (n:TGNode) WHERE n.id IN $ids RETURN {self._NODE_RETURN}", {"ids": node_ids}
        )
        found = {r["id"]: self._to_node(r) for r in rows}
        return [found[i] for i in node_ids if i in found]

    def neighbors(
        self, node_ids: list[str], edge_types: list[str] | None, depth: int = 1
    ) -> SubGraph:
        types = [self._label(t, EDGE_TYPES) for t in edge_types or []]
        rel = ":" + "|".join(types) if types else ""
        seen = set(node_ids)
        frontier = set(node_ids)
        edges: dict[tuple[str, str, str], Edge] = {}
        for _ in range(depth):
            if not frontier:
                break
            nxt: set[str] = set()
            for outgoing in (True, False):
                pattern = (
                    f"(n:TGNode)-[e{rel}]->(m:TGNode)"
                    if outgoing
                    else f"(m:TGNode)-[e{rel}]->(n:TGNode)"
                )
                rows = self._read(
                    f"MATCH {pattern} WHERE n.id IN $ids "
                    "RETURN n.id AS nid, m.id AS mid, type(e) AS t, e.props_json AS props",
                    {"ids": sorted(frontier)},
                )
                for r in rows:
                    s, t = (r["nid"], r["mid"]) if outgoing else (r["mid"], r["nid"])
                    edges[(s, t, r["t"])] = Edge(
                        source=s, target=t, type=r["t"], props=json.loads(r["props"] or "{}")
                    )
                    nxt.add(r["mid"])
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
        words = sorted(tokens(text))
        if not words:
            return []
        where = ["any(w IN $words WHERE n.name CONTAINS w)"]
        params: dict[str, Any] = {"words": words}
        if node_types:
            where.append("n.kind IN $kinds")
            params["kinds"] = node_types
        if doc_ids:
            where.append("n.doc_id IN $docs")
            params["docs"] = doc_ids
        rows = self._read(
            f"MATCH (n:TGNode) WHERE {' AND '.join(where)} RETURN {self._NODE_RETURN} LIMIT 5000",
            params,
        )
        return rank_nodes(text, [self._to_node(r) for r in rows], limit)

    def get_clause_chunks(self, clause_ids: list[str]) -> list[str]:
        out: list[str] = []
        for n in self.get_nodes(clause_ids):
            if n.type in TEXT_NODE_TYPES:
                out.extend(n.props.get("chunk_ids") or [])
        return list(dict.fromkeys(out))

    def export_subgraph(self, node_ids: list[str], depth: int) -> dict:
        return subgraph_to_dict(self.neighbors(node_ids, None, depth))

    def stats(self) -> dict[str, dict[str, int]]:
        nodes = self._read("MATCH (n:TGNode) RETURN n.kind AS k, count(n) AS c", {})
        edges = self._read(
            "MATCH (a:TGNode)-[e]->(b:TGNode) RETURN type(e) AS k, count(e) AS c", {}
        )
        return {
            "nodes": {r["k"]: r["c"] for r in nodes},
            "edges": {r["k"]: r["c"] for r in edges},
        }
