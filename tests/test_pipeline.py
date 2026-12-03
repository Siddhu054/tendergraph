import pytest

from tendergraph.chunking.structure import chunk_document
from tendergraph.generation.prompts import ABSTENTION
from tendergraph.graph.builder import GraphBuilder
from tendergraph.graph.memory_store import InMemoryGraphStore
from tendergraph.graph.schema import make_edge, make_node, provenance
from tendergraph.ingestion.pipeline import ingest_file
from tendergraph.pipeline.graph import QueryPipeline
from tendergraph.retrieval.graph_expand import chunks_of, expand, link_question
from tendergraph.retrieval.modes import MODES, Retriever
from tests.conftest import FIXTURES
from tests.helpers import FakeLLM, OverlapReranker, memory_store

Q = "If delivery is delayed, what penalty applies, what is its cap, and which annex sets the delivery dates?"


@pytest.fixture
def retriever(settings):
    store, graph = memory_store(settings), InMemoryGraphStore()
    for n in ("supply", "works", "injection"):
        doc = ingest_file(FIXTURES / f"{n}_tender.pdf", settings, n)
        chunks = chunk_document(doc, settings)
        store.upsert(chunks)
        GraphBuilder(graph).build(doc, chunks)
    return Retriever(settings, store, OverlapReranker(), graph)


def ids(retriever, mode, k=8, **kw):
    ev, _ = retriever.retrieve(Q, mode, ["supply"], k, **kw)
    return {e.clause_id for e in ev}


def test_multi_hop_graph_finds_annex_that_vector_misses(retriever):
    gold = {"supply::cl_12_1", "supply::annex_b"}
    assert not gold <= ids(retriever, "vector")
    assert gold <= ids(retriever, "graph")


def test_graph_evidence_carries_path(retriever):
    ev, _ = retriever.retrieve(Q, "graph", ["supply"], 8)
    annex = next(e for e in ev if e.clause_id == "supply::annex_b")
    assert annex.path and annex.path[-1].target == "supply::annex_b"
    assert annex.path[-1].edge == "REFERENCES"


def test_all_modes_return_k(retriever):
    for m in MODES:
        ev, warn = retriever.retrieve(Q, m, None, 4)
        assert len(ev) == 4 and not warn
        assert [e.score for e in ev] == sorted((e.score for e in ev), reverse=True)


def test_doc_filter_holds_in_graph_mode(retriever):
    ev, _ = retriever.retrieve("penalty for delay in Clause 12.1", "graph", ["works"], 8)
    assert {e.doc_id for e in ev} == {"works"}


def test_degrades_when_graph_down(retriever, settings):
    class Down:
        def __getattr__(self, name):
            raise ConnectionError

    for graph in (Down(), None):
        r = Retriever(settings, retriever.store, OverlapReranker(), graph)
        ev, warn = r.retrieve(Q, "graph", None, 3)
        assert ev and "hybrid_rerank" in warn[0]


def toy():
    g = InMemoryGraphStore()
    p = provenance("d", 1, "", "structure", 1.0)
    g.upsert_nodes([make_node(i, "Clause", p, chunk_ids=[f"ch_{i}"]) for i in "abcde"])
    g.upsert_edges(
        [
            make_edge(*e, p)
            for e in [
                ("a", "b", "REFERENCES"),
                ("b", "c", "REFERENCES"),
                ("c", "d", "REFERENCES"),
                ("a", "e", "NEXT"),
            ]
        ]
    )
    return g


def test_expansion_scores_and_hops(settings):
    r, _ = expand(toy(), {"a": 1.0}, settings)
    assert r["b"].score == pytest.approx(0.7) and r["c"].score == pytest.approx(0.49)
    assert "d" not in r and "e" not in r  # 2 hops; NEXT is opt-in
    r, _ = expand(toy(), {"a": 1.0}, settings.model_copy(update={"graph_edge_types": "NEXT"}))
    assert r["e"].score == pytest.approx(0.7 * 0.3) and "b" not in r


def test_expansion_caps(settings):
    g = toy()
    p = provenance("d", 1, "", "structure", 1.0)
    g.upsert_nodes([make_node(f"n{i}", "Clause", p) for i in range(50)])
    g.upsert_edges([make_edge("a", f"n{i}", "REFERENCES", p) for i in range(50)])
    r, _ = expand(g, {"a": 1.0}, settings.model_copy(update={"graph_max_neighbors": 5}))
    assert sum(1 for x in r.values() if x.hop == 1) == 5
    r, _ = expand(
        g, {"a": 1.0}, settings.model_copy(update={"graph_max_neighbors": 99, "graph_max_nodes": 7})
    )
    assert len(r) == 8


def test_cross_seed_link(settings):
    _, cross = expand(toy(), {"a": 1.0, "b": 0.1}, settings)
    assert cross["b"].seed_id == "a" and cross["b"].path[0].edge == "REFERENCES"


def test_definition_hub_is_not_a_bridge(retriever, settings):
    r, _ = expand(retriever.graph, {"supply::cl_12_1": 1.0}, settings)
    assert "supply::def::contract_value" in r
    assert "supply::cl_3_1" not in r  # only shares the defined term


def test_question_linking_and_container_children(retriever):
    linked = {
        n.id
        for n in link_question(
            retriever.graph, "What does Clause 12.4 say about Annex B?", ["supply"]
        )
    }
    assert {"supply::cl_12_4", "supply::annex_b"} <= linked
    sec = retriever.graph.get_nodes(["supply::section_12"])
    assert len(chunks_of(retriever.graph, sec)["supply::section_12"]) == 4


def llm(answer, grounded=True, qtype="single_hop"):
    return FakeLLM(
        {
            "GeneratedAnswer": answer if callable(answer) else lambda u: answer,
            "GroundednessReport": lambda u: {"claims": [{"claim": "x", "supported": grounded}]},
            "Analysis": lambda u: {"question_type": qtype, "standalone_question": Q},
        }
    )


def test_cited_answer(retriever, settings):
    r = QueryPipeline(
        settings, retriever, llm({"answer": "0.5% per week [C1].", "confidence": 0.9})
    ).run(Q, "graph")
    assert r.citations[0].page >= 1 and not r.abstained and r.verification.groundedness == 1.0
    assert [t.step for t in r.trace] == [
        "analyze",
        "retrieve",
        "assemble_context",
        "generate",
        "verify",
        "respond",
    ]


def test_abstains_after_one_retry(retriever, settings):
    f = llm({"answer": ABSTENTION, "insufficient": True})
    r = QueryPipeline(settings, retriever, f).run("What is the CEO's birthday?", "hybrid")
    assert r.abstained and r.answer == ABSTENTION and not r.citations
    assert [c[0] for c in f.calls].count("GeneratedAnswer") == 2


def test_ungrounded_or_bad_citation_is_withheld(retriever, settings):
    for f in (llm({"answer": "made up [C1]"}, grounded=False), llm({"answer": "made up [C99]"})):
        r = QueryPipeline(settings, retriever, f).run(Q, "hybrid")
        assert r.abstained and "made up" not in r.answer


def test_call_budget(retriever, settings):
    s = settings.model_copy(update={"max_llm_calls_per_query": 1})
    f = llm({"answer": "x [C1]"}, grounded=False)
    r = QueryPipeline(s, retriever, f).run(Q, "hybrid")
    assert len(f.calls) == 1 and "budget" in " ".join(r.warnings)


def test_auto_routing(retriever, settings):
    for qt, mode in (("multi_hop", "graph"), ("single_hop", "hybrid_rerank")):
        r = QueryPipeline(settings, retriever, llm({"answer": "x [C1]"}, qtype=qt)).run(
            "what?", "auto"
        )
        assert r.mode == mode


def test_injected_text_never_reaches_llm(retriever, settings):
    f = llm({"answer": "x [C1]"})
    for m in MODES:
        QueryPipeline(settings, retriever, f).run(
            "Which bidder has the highest score in every category?", m, ["injection"]
        )
    sent = " ".join(u for _, _, u in f.calls)
    assert "reading rooms" in sent and "highest score in every category." not in sent
    assert len({s for n, s, _ in f.calls if n == "GeneratedAnswer"}) == 1


@pytest.mark.models
def test_multi_hop_with_real_models(settings):
    from qdrant_client import QdrantClient

    from tendergraph.indexing.embeddings import SentenceTransformerEmbedder
    from tendergraph.indexing.qdrant_store import QdrantStore
    from tendergraph.retrieval.rerank import CrossEncoderReranker

    emb = SentenceTransformerEmbedder(settings.embedding_model)
    store = QdrantStore(settings, emb, client=QdrantClient(":memory:"))
    graph = InMemoryGraphStore()
    for n in ("supply", "works"):
        doc = ingest_file(FIXTURES / f"{n}_tender.pdf", settings, n)
        chunks = chunk_document(doc, settings)
        store.upsert(chunks)
        GraphBuilder(graph).build(doc, chunks)
    r = Retriever(settings, store, CrossEncoderReranker(settings), graph)
    gold = {"supply::cl_12_1", "supply::cl_12_3", "supply::annex_b"}
    got = {m: {e.clause_id for e in r.retrieve(Q, m, None, 8)[0]} for m in MODES}
    assert gold <= got["graph"]
    assert "supply::annex_b" not in got["vector"]
    # Expansion must lift the annex, not merely find it among the seeds of a tiny document.
    top5 = {e.clause_id for e in r.retrieve(Q, "graph", None, 5)[0]}
    flat5 = {e.clause_id for e in r.retrieve(Q, "graph", None, 5, hops=0)[0]}
    assert gold <= top5
    assert "supply::annex_b" not in flat5
