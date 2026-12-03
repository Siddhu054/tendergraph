"""Mode 4: expand hybrid seeds through the knowledge graph.

score(node) = seed_score * decay^hop * product of edge weights along the path
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tendergraph.config import Settings
from tendergraph.graph.crossrefs import ReferenceResolver, detect_references
from tendergraph.graph.schema import TEXT_NODE_TYPES
from tendergraph.interfaces import GraphStore
from tendergraph.models import Edge, Node, PathStep

EDGE_WEIGHTS: dict[str, float] = {
    "REFERENCES": 1.0,
    "OVERRIDES": 1.0,
    "SUBJECT_TO_CLAUSE": 1.0,
    "DEFINES": 0.9,
    "USES_TERM": 0.8,
    "TRIGGERED_BY": 0.8,
    "IMPOSES": 0.8,
    "HAS_AMOUNT": 0.6,
    "CONTAINS": 0.4,
    "NEXT": 0.3,
}
# Walked unless the configuration names other types. NEXT is opt-in: adjacency is weak evidence.
DEFAULT_EDGE_TYPES = [
    "REFERENCES", "OVERRIDES", "SUBJECT_TO_CLAUSE", "DEFINES", "USES_TERM", "TRIGGERED_BY", "IMPOSES",
]  # fmt: skip
REVERSE_FACTOR = 0.7  # "cited by" is weaker evidence than "cites"
MAX_CONTAINER_CHILDREN = 5
LINKABLE = ["Definition", "Event", "Penalty", "Annex", "Standard"]


@dataclass
class Reached:
    node_id: str
    score: float
    hop: int
    path: list[PathStep] = field(default_factory=list)
    seed_id: str = ""


def link_question(
    store: GraphStore, question: str, doc_ids: list[str], limit: int = 6
) -> list[Node]:
    """Nodes the question names directly: clause numbers, annexes, defined terms, events."""
    out: dict[str, Node] = {}
    refs = detect_references(question)
    if refs:
        for doc_id in doc_ids:
            contents = store.neighbors([doc_id], ["CONTAINS"], depth=4)
            nodes = [n for n in contents.nodes if n.type in TEXT_NODE_TYPES]
            resolver = ReferenceResolver(nodes)
            anywhere = Node(id="question", type="Clause", props={})
            for ref in refs:
                if hit := resolver.resolve(ref, anywhere):
                    out[hit[0].id] = hit[0]
    for n in store.find_nodes(question, LINKABLE, limit, doc_ids or None):
        out[n.id] = n
    return list(out.values())


def expand(
    store: GraphStore, seeds: dict[str, float], settings: Settings
) -> tuple[dict[str, Reached], dict[str, Reached]]:
    """Best-score expansion from `seeds` ({node_id: score}) with hop and fan-out caps.

    Returns every reached node, plus the best path from *another* seed to each seed: a weak seed
    that a strong seed refers to deserves credit for that link.
    """
    types = settings.edge_type_list or DEFAULT_EDGE_TYPES
    best: dict[str, Reached] = {i: Reached(i, s, 0, [], i) for i, s in seeds.items()}
    cross: dict[str, Reached] = {}
    kinds = {n.id: n for n in store.get_nodes(list(seeds))}
    frontier = list(best)
    for hop in range(1, settings.graph_expand_hops + 1):
        if not frontier or len(best) - len(seeds) >= settings.graph_max_nodes:
            break
        sg = store.neighbors(frontier, types, 1)
        kinds.update({n.id: n for n in sg.nodes})
        adjacent: dict[str, list[tuple[float, str, Edge, bool]]] = {}
        front = set(frontier)
        for e in sg.edges:
            w = EDGE_WEIGHTS.get(e.type, 0.5) * float(e.props.get("confidence", 1.0))
            if e.source in front:
                adjacent.setdefault(e.source, []).append((w, e.target, e, False))
            if e.target in front:
                adjacent.setdefault(e.target, []).append((w * REVERSE_FACTOR, e.source, e, True))
        found: dict[str, Reached] = {}
        for nid in frontier:
            cur = best[nid]
            options = [
                o
                for o in adjacent.get(nid, [])
                if not _is_hub_exit(kinds.get(nid), cur, o[2], o[3])
            ]
            options.sort(key=lambda o: (-o[0], o[1]))
            for w, other, e, rev in options[: settings.graph_max_neighbors]:
                score = cur.score * settings.graph_decay * w
                step = PathStep(source=nid, edge=e.type, target=other, reverse=rev)
                if other in seeds:
                    prev = cross.get(other)
                    if other != cur.seed_id and (prev is None or prev.score < score):
                        cross[other] = Reached(other, score, hop, [*cur.path, step], cur.seed_id)
                    continue
                old = found.get(other) or best.get(other)
                if old and old.score >= score:
                    continue
                found[other] = Reached(other, score, hop, [*cur.path, step], cur.seed_id)
        # Keep the strongest new nodes within the total cap.
        room = settings.graph_max_nodes - (len(best) - len(seeds))
        ranked = sorted(found.values(), key=lambda r: (-r.score, r.node_id))
        frontier = []
        for r in ranked:
            if r.node_id not in best:
                if room <= 0:
                    continue
                room -= 1
            best[r.node_id] = r
            frontier.append(r.node_id)
    return best, cross


def _is_hub_exit(node: Node | None, cur: Reached, edge: Edge, reverse: bool) -> bool:
    """Leaving a term towards every clause that uses it floods the result.

    Allowed only when the question itself named the term (the node is a seed).
    """
    return (
        node is not None
        and cur.hop > 0
        and node.type == "Definition"
        and edge.type == "USES_TERM"
        and reverse
    )


def chunks_of(store: GraphStore, nodes: list[Node]) -> dict[str, list[str]]:
    """Map each node to chunk ids: own chunks, provenance chunk, or children of a bare container."""
    out: dict[str, list[str]] = {}
    for n in nodes:
        if n.type in TEXT_NODE_TYPES:
            ids = list(n.props.get("chunk_ids") or [])
            if not ids:
                sg = store.neighbors([n.id], ["CONTAINS"], 1)
                kids = {e.target for e in sg.edges if e.source == n.id}
                children = sorted(
                    (c for c in sg.nodes if c.id in kids), key=lambda c: c.props.get("order", 0)
                )
                for c in children[:MAX_CONTAINER_CHILDREN]:
                    ids.extend((c.props.get("chunk_ids") or [])[:1])
            out[n.id] = ids
        elif n.type != "Document" and n.props.get("chunk_id"):
            out[n.id] = [n.props["chunk_id"]]
    return out
