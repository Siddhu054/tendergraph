"""Build the knowledge graph of one document from its chunks and parsed structure."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from tendergraph.chunking.numbering import ANNEX_KINDS
from tendergraph.chunking.structure import Unit, segment_units
from tendergraph.graph.crossrefs import ReferenceResolver, detect_references
from tendergraph.graph.extractor import ClauseExtraction, ClauseExtractor
from tendergraph.graph.resolution import (
    canonical_map,
    normalize_standard,
    resolve_party,
    term_pattern,
)
from tendergraph.graph.schema import Method, make_edge, make_node, provenance, slugify
from tendergraph.interfaces import Embedder, GraphStore
from tendergraph.models import Chunk, Edge, Node, ParsedDocument

log = logging.getLogger(__name__)
_DEF_RE = re.compile(
    r"[\"“](?P<term>[^\"”]{2,60})[\"”]\s+(?:means|shall mean|refers to)\s+"
    r"(?P<meaning>[^.;]{5,400})"
)


class BuildReport(BaseModel):
    doc_id: str
    nodes: int = 0
    edges: int = 0
    references_found: int = 0
    references_resolved: int = 0
    unresolved: list[dict] = Field(default_factory=list)
    extraction_enabled: bool = False
    extraction_dropped: int = 0
    extraction_failed: int = 0

    @property
    def resolution_rate(self) -> float:
        return self.references_resolved / self.references_found if self.references_found else 1.0


class GraphBuilder:
    def __init__(
        self,
        store: GraphStore,
        extractor: ClauseExtractor | None = None,
        embedder: Embedder | None = None,
        workers: int = 4,
    ) -> None:
        self.store = store
        self.extractor = extractor
        self.embedder = embedder
        self.workers = workers

    def build(self, doc: ParsedDocument, chunks: list[Chunk]) -> BuildReport:
        """Create (replacing any earlier version of) the graph for one document."""
        b = _DocGraph(doc, chunks)
        b.add_structure()
        report = BuildReport(doc_id=doc.doc_id)
        b.add_references(report)
        b.add_regex_definitions()
        if self.extractor:
            report.extraction_enabled = True
            d0, f0 = self.extractor.dropped, self.extractor.failed
            todo = [c for c in chunks if not c.suspicious and len(c.text) >= 40]
            with ThreadPoolExecutor(self.workers) as pool:
                results = list(pool.map(self.extractor.extract, todo))
            b.add_extractions(list(zip(todo, results, strict=True)), self.embedder)
            report.extraction_dropped = self.extractor.dropped - d0
            report.extraction_failed = self.extractor.failed - f0
        b.add_term_usage()
        self.store.delete_doc(doc.doc_id)
        self.store.upsert_nodes(list(b.nodes.values()))
        self.store.upsert_edges(list(b.edges.values()))
        report.nodes, report.edges = len(b.nodes), len(b.edges)
        log.info(
            "graph %s: %d nodes, %d edges, %d/%d references resolved",
            doc.doc_id,
            report.nodes,
            report.edges,
            report.references_resolved,
            report.references_found,
        )
        return report


class _DocGraph:
    """Accumulates the nodes and edges of one document in memory."""

    def __init__(self, doc: ParsedDocument, chunks: list[Chunk]) -> None:
        self.doc = doc
        self.chunks = chunks
        self.nodes: dict[str, Node] = {}
        self.edges: dict[tuple[str, str, str], Edge] = {}
        self.by_clause: dict[str, list[Chunk]] = {}
        for c in chunks:
            for cid in c.clause_ids:
                self.by_clause.setdefault(cid, []).append(c)

    def _node(self, node: Node) -> str:
        self.nodes.setdefault(node.id, node)
        return node.id

    def _edge(self, edge: Edge) -> None:
        if edge.source != edge.target:
            self.edges.setdefault((edge.source, edge.target, edge.type), edge)

    def _prov(self, chunk: Chunk, method: Method, confidence: float) -> dict:
        return provenance(self.doc.doc_id, chunk.page_start, chunk.chunk_id, method, confidence)

    # --- structure -----------------------------------------------------------------------

    def add_structure(self) -> None:
        doc = self.doc
        root = doc.doc_id
        prov = provenance(doc.doc_id, 1, "", "structure", 1.0)
        self._node(
            make_node(
                root,
                "Document",
                prov,
                title=doc.title,
                issuer=doc.issuer,
                source_url=doc.source_url,
            )  # fmt: skip
        )
        section = root
        annex_scope = ""
        prev = ""
        numbered: dict[str, str] = {}  # clause number -> id within the current scope
        for order, unit in enumerate(segment_units(doc)):
            chunks = self.by_clause.get(unit.clause_id, [])
            if unit.kind == "front" and not chunks:
                continue
            node_type = (
                "Clause"
                if unit.kind in ("clause", "front")
                else "Annex"
                if unit.kind in ANNEX_KINDS
                else "Section"
            )
            if node_type == "Annex":
                annex_scope = unit.clause_id
            elif node_type == "Section":
                annex_scope = ""
            page = chunks[0].page_start if chunks else (unit.heading.page if unit.heading else 1)
            p = provenance(doc.doc_id, page, chunks[0].chunk_id if chunks else "", "structure", 1.0)
            self._node(
                self._unit_node(unit, node_type, chunks, p, order, annex_scope or section, page)
            )
            if node_type == "Clause":
                parent = section
                num = unit.number
                while "." in num:
                    num = num.rsplit(".", 1)[0]
                    if num in numbered:
                        parent = numbered[num]
                        break
                if unit.number:
                    numbered[unit.number] = unit.clause_id
            else:
                parent, section = root, unit.clause_id
                numbered = {}
            self._edge(make_edge(parent, unit.clause_id, "CONTAINS", p))
            if prev:
                self._edge(make_edge(prev, unit.clause_id, "NEXT", p))
            prev = unit.clause_id

    @staticmethod
    def _unit_node(
        unit: Unit,
        node_type: str,
        chunks: list[Chunk],
        prov: dict,
        order: int,
        scope: str,
        page: int,
    ) -> Node:
        return make_node(
            unit.clause_id,
            node_type,
            prov,
            number=unit.number,
            title=unit.title,
            unit_kind=unit.kind,
            heading_path=unit.path,
            scope=scope,
            order=order,
            text_summary=next((c.text[:200] for c in chunks if not c.suspicious), ""),
            page_start=page,
            page_end=max((c.page_end for c in chunks), default=page),
            chunk_ids=[c.chunk_id for c in chunks],
        )

    # --- stage A -------------------------------------------------------------------------

    def add_references(self, report: BuildReport) -> None:
        resolver = ReferenceResolver(list(self.nodes.values()))
        for chunk in self.chunks:
            # A fixed-size chunk may span clauses; attribute its references to the first.
            source = self.nodes.get(chunk.clause_id)
            if chunk.suspicious or source is None:
                continue
            for ref in detect_references(chunk.text):
                report.references_found += 1
                hit = resolver.resolve(ref, source)
                if hit is None:
                    report.unresolved.append(
                        {"clause_id": chunk.clause_id, "page": chunk.page_start, "text": ref.text}
                    )
                    continue
                report.references_resolved += 1
                target, conf = hit
                prov = self._prov(chunk, "regex", conf)
                self._edge(make_edge(source.id, target.id, "REFERENCES", prov, text=ref.text))
                if ref.relation != "REFERENCES":
                    self._edge(make_edge(source.id, target.id, ref.relation, prov, text=ref.text))

    # --- definitions ---------------------------------------------------------------------

    def _definition(
        self, chunk: Chunk, term: str, meaning: str, method: Method, conf: float
    ) -> None:
        prov = self._prov(chunk, method, conf)
        nid = f"{self.doc.doc_id}::def::{slugify(term)}"
        self._node(
            make_node(
                nid,
                "Definition",
                prov,
                term=term.strip(),
                meaning=meaning.strip(),
                clause_id=chunk.clause_id,
            )  # fmt: skip
        )
        self._edge(make_edge(chunk.clause_id, nid, "DEFINES", prov))

    def add_regex_definitions(self) -> None:
        for c in self.chunks:
            if c.suspicious or c.clause_id not in self.nodes:
                continue
            for m in _DEF_RE.finditer(c.text):
                self._definition(c, m.group("term"), m.group("meaning"), "regex", 0.95)

    def add_term_usage(self) -> None:
        # Only capitalised terms are distinctive enough to match in running text.
        pats = [
            (n, term_pattern(n.props["term"]))
            for n in self.nodes.values()
            if n.type == "Definition" and n.props["term"][:1].isupper()
        ]
        for c in self.chunks:
            if c.suspicious or c.clause_id not in self.nodes:
                continue
            for n, pat in pats:
                if n.props["clause_id"] != c.clause_id and pat.search(c.text):
                    prov = self._prov(c, "regex", 0.9)
                    self._edge(make_edge(c.clause_id, n.id, "USES_TERM", prov))

    # --- stages B and C ------------------------------------------------------------------

    def add_extractions(
        self, items: list[tuple[Chunk, ClauseExtraction]], embedder: Embedder | None
    ) -> None:
        items = [(c, x) for c, x in items if c.clause_id in self.nodes]
        names: list[str] = []
        for _, x in items:
            names += x.events
            names += [p.trigger_event for p in x.penalties if p.trigger_event]
            names += [d.anchor_event for d in x.deadlines if d.anchor_event]
        events = canonical_map([n for n in names if n.strip()], embedder)
        for chunk, x in items:
            self._add_one(chunk, x, events)

    def _add_one(self, chunk: Chunk, x: ClauseExtraction, events: dict[str, str]) -> None:
        doc, cid = self.doc.doc_id, chunk.clause_id
        prov = self._prov(chunk, "llm", 0.85)

        def event(name: str | None) -> str | None:
            if not name or not name.strip():
                return None
            canon = events[name]
            nid = f"{doc}::event::{slugify(canon)}"
            return self._node(make_node(nid, "Event", prov, name=canon))

        def party(name: str | None) -> str | None:
            if not name or not name.strip():
                return None
            canon, role = resolve_party(name)
            nid = f"{doc}::party::{slugify(canon)}"
            return self._node(make_node(nid, "Party", prov, name=canon, role=role))

        def fact(tag: str, node_type: str, label: str, quote: str, **props: str) -> str:
            nid = f"{cid}::{tag}::{slugify(label)}"
            node = make_node(nid, node_type, prov, clause_id=cid, evidence_quote=quote, **props)
            return self._node(node)

        for d in x.definitions:
            self._definition(chunk, d.term, d.meaning, "llm", 0.85)
        for code in x.standards:
            s = normalize_standard(code)
            nid = self._node(make_node(f"{doc}::std::{slugify(s)}", "Standard", prov, name=s))
            self._edge(make_edge(cid, nid, "SUBJECT_TO", prov))
        for name in x.parties:
            party(name)
        for name in x.events:
            event(name)
        for o in x.obligations:
            nid = fact(
                "obl", "Obligation", o.description, o.evidence_quote,
                description=o.description, actor=o.actor or "",
            )  # fmt: skip
            self._edge(make_edge(cid, nid, "IMPOSES", prov))
            if pid := party(o.actor):
                self._edge(make_edge(nid, pid, "APPLIES_TO", prov))
        penalties: list[tuple[str, str]] = []
        for p in x.penalties:
            nid = fact(
                "pen", "Penalty", p.description, p.evidence_quote,
                description=p.description, trigger=p.trigger_event or "",
                formula=p.formula or "", cap=p.cap or "",
            )  # fmt: skip
            penalties.append((nid, p.evidence_quote))
            self._edge(make_edge(cid, nid, "IMPOSES", prov))
            if eid := event(p.trigger_event):
                self._edge(make_edge(nid, eid, "TRIGGERED_BY", prov))
            if pid := party(p.applies_to):
                self._edge(make_edge(nid, pid, "APPLIES_TO", prov))
        for dl in x.deadlines:
            nid = fact(
                "ddl", "Deadline", dl.description, dl.evidence_quote,
                description=dl.description, value=dl.value or "", unit=dl.unit or "",
                anchor_event=dl.anchor_event or "",
            )  # fmt: skip
            self._edge(make_edge(cid, nid, "IMPOSES", prov))
            if eid := event(dl.anchor_event):
                self._edge(make_edge(nid, eid, "TRIGGERED_BY", prov))
        for a in x.amounts:
            nid = fact(
                "amt", "Amount", a.value, a.evidence_quote,
                value=a.value, currency=a.currency or "", basis=a.basis or "",
            )  # fmt: skip
            # Attach to the penalty that quotes the figure, otherwise to the clause itself.
            owner = next((i for i, quote in penalties if a.value.lower() in quote.lower()), cid)
            self._edge(make_edge(owner, nid, "HAS_AMOUNT", prov))
