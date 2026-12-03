"""Node and edge vocabulary of the knowledge graph."""

from __future__ import annotations

import re
from typing import Any, Literal

from tendergraph.models import Edge, Node

NODE_TYPES = [
    "Document", "Section", "Clause", "Annex", "Definition", "Party", "Obligation",
    "Deadline", "Amount", "Penalty", "Standard", "Event",
]  # fmt: skip
EDGE_TYPES = [
    "CONTAINS", "REFERENCES", "DEFINES", "USES_TERM", "IMPOSES", "APPLIES_TO", "TRIGGERED_BY",
    "HAS_AMOUNT", "SUBJECT_TO", "OVERRIDES", "SUBJECT_TO_CLAUSE", "NEXT",
]  # fmt: skip
TEXT_NODE_TYPES = {"Clause", "Section", "Annex"}  # nodes that own chunks

Method = Literal["regex", "llm", "structure"]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60]


def provenance(
    doc_id: str, page: int, chunk_id: str, method: Method, confidence: float
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "page": page,
        "chunk_id": chunk_id,
        "extraction_method": method,
        "confidence": confidence,
    }


def make_node(node_id: str, node_type: str, prov: dict[str, Any], **props: Any) -> Node:
    if node_type not in NODE_TYPES:
        raise ValueError(f"Unknown node type {node_type}")
    return Node(id=node_id, type=node_type, props={**props, **prov})


def make_edge(source: str, target: str, edge_type: str, prov: dict[str, Any], **props: Any) -> Edge:
    if edge_type not in EDGE_TYPES:
        raise ValueError(f"Unknown edge type {edge_type}")
    return Edge(source=source, target=target, type=edge_type, props={**props, **prov})


def node_name(node: Node) -> str:
    p = node.props
    number = str(p.get("number") or "")
    title = str(
        p.get("title")
        or p.get("term")
        or p.get("name")
        or p.get("description")
        or p.get("value")
        or ""
    )
    return f"{number} {title}".strip() or node.id
