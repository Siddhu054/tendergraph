import pytest

from tendergraph.chunking.structure import chunk_document
from tendergraph.ingestion.parser import parse_document
from tendergraph.retrieval.hybrid import hybrid_search, rrf
from tendergraph.retrieval.vector import vector_search
from tests.conftest import FIXTURES
from tests.helpers import memory_store


@pytest.fixture
def store(settings):
    st = memory_store(settings)
    for n in ("supply", "works"):
        doc = parse_document(FIXTURES / f"{n}_tender.pdf", n, settings)
        st.upsert(chunk_document(doc, settings))
    return st


def test_rrf():
    s = rrf([["a", "b"], ["b", "c"]], 60)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert max(s, key=s.get) == "b"


def test_direct_question_hits_known_clause(store):
    q = "Which standards shall structural steel conform to?"
    assert vector_search(store, q, 3)[0].clause_id == "works::cl_1_2"
    assert hybrid_search(store, q, 3)[0].clause_id == "works::cl_1_2"


def test_doc_filter_idempotent_and_delete(store, settings):
    n = store.count()
    doc = parse_document(FIXTURES / "works_tender.pdf", "works", settings)
    store.upsert(chunk_document(doc, settings))
    assert store.count() == n
    assert {e.doc_id for e in vector_search(store, "penalty", 5, ["works"])} == {"works"}
    store.delete_doc("works")
    assert {c.chunk.doc_id for c in store.search_dense("steel", 50)} == {"supply"}


def test_dimension_mismatch_is_reported(store, settings):
    from tendergraph.indexing.embeddings import HashingEmbedder
    from tendergraph.indexing.qdrant_store import QdrantStore

    other = QdrantStore(settings, HashingEmbedder(64), client=store.client)
    with pytest.raises(RuntimeError, match="re-index"):
        other.ensure_collection()


def test_get_preserves_order(store):
    ids = [s.chunk.chunk_id for s in store.search_dense("bid", 3)][::-1]
    assert [c.chunk_id for c in store.get(ids)] == ids
