import os

import pytest

from tendergraph.chunking.structure import chunk_document
from tendergraph.graph.builder import GraphBuilder
from tendergraph.graph.crossrefs import detect_references
from tendergraph.graph.extractor import (
    ClauseExtraction,
    ClauseExtractor,
    quote_in_text,
    validate_extraction,
)
from tendergraph.graph.memory_store import InMemoryGraphStore
from tendergraph.graph.resolution import canonical_map, normalize_standard, resolve_party
from tendergraph.ingestion.parser import parse_document
from tendergraph.ingestion.pipeline import ingest_file
from tests.conftest import FIXTURES
from tests.helpers import FakeLLM

LD_QUOTE = "liquidated damages of 0.5% of the Contract Value per week of delay"


def fake_extraction(user):
    if LD_QUOTE in user:
        return {
            "penalties": [
                {
                    "description": "Liquidated damages for late delivery",
                    "trigger_event": "delay",
                    "formula": "0.5% of the Contract Value per week",
                    "applies_to": "the Contractor",
                    "evidence_quote": LD_QUOTE,
                },
                {
                    "description": "Invented",
                    "formula": "9% per day",
                    "evidence_quote": "a fine of 9% per day applies",
                },
            ],
            "amounts": [{"value": "0.5%", "basis": "percent", "evidence_quote": LD_QUOTE}],
            "parties": ["Contractor", "successful bidder"],
        }
    if "ISO 9001" in user:
        return {"standards": ["ISO 9001", "ISO 14001"]}
    return {}


def build(settings, name, store=None, llm=True):
    doc = parse_document(FIXTURES / f"{name}_tender.pdf", name, settings)
    chunks = chunk_document(doc, settings)
    store = store or InMemoryGraphStore()
    ex = ClauseExtractor(FakeLLM({"ClauseExtraction": fake_extraction}), "m") if llm else None
    return store, GraphBuilder(store, ex).build(doc, chunks), chunks


def edges(store, node, etype):
    return {(e.source, e.target) for e in store.neighbors([node], [etype]).edges}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("subject to Clause 12.3.", [("clause", "12.3", "SUBJECT_TO_CLAUSE")]),
        ("Notwithstanding Clause 9, the", [("clause", "9", "OVERRIDES")]),
        ("as per clause 14.2(b) and", [("clause", "14.2", "REFERENCES")]),
        (
            "Clauses 4.1, 4.2 and 4.3 apply",
            [("clause", n, "REFERENCES") for n in ("4.1", "4.2", "4.3")],
        ),
        ("see Article IV", [("article", "4", "REFERENCES")]),
        (
            "in Annex III or Appendix B",
            [("annex", "3", "REFERENCES"), ("appendix", "B", "REFERENCES")],
        ),
        ("refer Annexure-II", [("annex", "2", "REFERENCES")]),
        (
            "Schedule 2; paragraph 3.1",
            [("schedule", "2", "REFERENCES"), ("paragraph", "3.1", "REFERENCES")],
        ),
        ("in accordance with GCC 14.1", [("clause", "14.1", "REFERENCES")]),
        ("Section 5 of the Companies Act, 2013", []),
        ("the clause shall apply to a bidder", []),
        ("schedule of works", []),
        ("section a of the building", []),
    ],
)
def test_detect(text, expected):
    assert [(r.kind, r.number, r.relation) for r in detect_references(text)] == expected


def test_fixture_reference_edges(settings):
    store, report, _ = build(settings, "supply")
    refs = edges(store, "supply::cl_12_1", "REFERENCES")
    assert ("supply::cl_12_1", "supply::cl_12_3") in refs
    assert ("supply::cl_1_2", "supply::annex_b") in edges(store, "supply::cl_1_2", "REFERENCES")
    assert ("supply::cl_12_4", "supply::cl_12_2") in edges(store, "supply::cl_12_4", "OVERRIDES")
    assert ("supply::cl_12_1", "supply::cl_12_3") in edges(
        store, "supply::cl_12_1", "SUBJECT_TO_CLAUSE"
    )
    assert report.references_found >= 9 and report.resolution_rate >= 0.9


def test_works_fixture_references(settings):
    store, report, _ = build(settings, "works")
    assert ("works::cl_4_2", "works::schedule_1") in edges(store, "works::cl_4_2", "REFERENCES")
    assert ("works::cl_3_3", "works::cl_5_2") in edges(store, "works::cl_3_3", "REFERENCES")
    assert report.resolution_rate >= 0.9


def test_penalty_extracted_and_hallucination_dropped(settings):
    store, report, _ = build(settings, "supply")
    sg = store.neighbors(["supply::cl_12_1"], ["IMPOSES"])
    pens = [n for n in sg.nodes if n.type == "Penalty"]
    assert len(pens) == 1 and pens[0].props["formula"].startswith("0.5%")
    p = pens[0].props
    assert p["page"] == 3 and p["extraction_method"] == "llm" and p["chunk_id"]
    # invented penalty, ISO 14001, and a party that is not in the clause
    assert report.extraction_dropped == 3
    out = {e.type for e in store.neighbors([pens[0].id], None).edges}
    assert {"TRIGGERED_BY", "APPLIES_TO", "HAS_AMOUNT"} <= out
    assert store.stats()["nodes"]["Standard"] == 1


def test_definitions_and_term_usage(settings):
    store, _, _ = build(settings, "supply", llm=False)
    d = "supply::def::delivery_date"
    assert ("supply::cl_1_2", d) in edges(store, d, "DEFINES")
    assert ("supply::cl_12_1", d) in edges(store, d, "USES_TERM")


def test_rebuild_is_idempotent_and_provenance_everywhere(settings):
    store, _, _ = build(settings, "supply")
    s1 = store.stats()
    build(settings, "supply", store)
    assert store.stats() == s1
    sg = store.neighbors(["supply"], None, 10)
    want = {"doc_id", "page", "chunk_id", "extraction_method", "confidence"}
    for item in [*sg.nodes, *sg.edges]:
        assert want <= item.props.keys()


def test_suspicious_chunks_never_reach_llm(settings):
    doc = ingest_file(FIXTURES / "injection_tender.pdf", settings, "inj")
    llm = FakeLLM()
    chunks = chunk_document(doc, settings)
    GraphBuilder(InMemoryGraphStore(), ClauseExtractor(llm, "m")).build(doc, chunks)
    sent = " ".join(u for _, _, u in llm.calls)
    assert llm.calls and "highest score" not in sent and "hidden sentence" not in sent


def test_extraction_failure_is_counted(settings):
    def boom(u):
        raise RuntimeError

    ex = ClauseExtractor(FakeLLM({"ClauseExtraction": boom}), "m")
    _, _, chunks = build(settings, "supply", llm=False)
    assert ex.extract(chunks[2]) == ClauseExtraction() and ex.failed == 1


def test_quote_validation():
    text = "The Contractor shall pay 5% of the Contract Value per week."
    assert quote_in_text("pay 5% of the  contract value", text)
    assert not quote_in_text("pay 50% of the Contract Value per week", text)
    assert not quote_in_text("", text)
    assert not quote_in_text("the bank will issue a letter", text)


def test_figures_must_be_in_text():
    pen = {"description": "x", "formula": "7% per week", "evidence_quote": "pay 5% of the value"}
    ex = ClauseExtraction.model_validate({"penalties": [pen]})
    clean, dropped = validate_extraction(ex, "shall pay 5% of the value")
    assert not clean.penalties and dropped == 1


def test_entity_resolution():
    assert resolve_party("the Contractor") == resolve_party("successful bidder")
    assert normalize_standard("iso-9001") == normalize_standard("ISO9001") == "ISO 9001"

    class E:
        dim = 2

        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    m = canonical_map(["delivery delay", "Late delivery", "stage 1", "stage 2"], E())
    assert m["Late delivery"] == "delivery delay" and m["stage 1"] != m["stage 2"]


def test_memory_store_persists(tmp_path, settings):
    p = tmp_path / "g.json"
    store, _, _ = build(settings, "works", InMemoryGraphStore(p))
    assert InMemoryGraphStore(p).stats() == store.stats()


def test_find_nodes(settings):
    store, _, _ = build(settings, "supply")
    hits = store.find_nodes("What does Delivery Date mean?", ["Definition"], 3)
    assert hits[0].id == "supply::def::delivery_date"
    assert store.find_nodes("Delivery Date", ["Definition"], 3, ["other"]) == []


def test_unknown_labels_rejected():
    from tendergraph.graph.cypher_store import CypherGraphStore
    from tendergraph.models import Edge

    with pytest.raises(ValueError):
        CypherGraphStore().upsert_edges([Edge(source="a", target="b", type="X]->() DELETE n //")])


@pytest.mark.services
def test_arcade_matches_memory(settings):
    from tendergraph.graph.arcade_store import ArcadeGraphStore

    s = settings.model_copy(
        update={
            "graph_url": os.environ["TG_TEST_ARCADE_URL"],
            "graph_password": os.environ["TG_TEST_ARCADE_PASSWORD"],
            "graph_database": "tg_test",
        }
    )
    arcade = ArcadeGraphStore(s)
    mem, _, _ = build(settings, "supply")
    build(settings, "supply", arcade)
    build(settings, "supply", arcade)
    assert arcade.stats() == mem.stats()

    def keys(sg):
        return {(e.source, e.target, e.type) for e in sg.edges}

    for types in (None, ["REFERENCES"], ["USES_TERM", "DEFINES"]):
        for depth in (1, 2):
            a = arcade.neighbors(["supply::cl_12_1"], types, depth)
            m = mem.neighbors(["supply::cl_12_1"], types, depth)
            assert keys(a) == keys(m)
            assert {n.id: n.props for n in a.nodes} == {n.id: n.props for n in m.nodes}
    ids = ["supply::cl_12_1"]
    assert arcade.get_clause_chunks(ids) == mem.get_clause_chunks(ids)
    q = "What does Delivery Date mean?"
    want = [n.id for n in mem.find_nodes(q, None, 5)]
    assert [n.id for n in arcade.find_nodes(q, None, 5)] == want
    arcade.delete_doc("supply")
    assert arcade.stats() == {"nodes": {}, "edges": {}}
