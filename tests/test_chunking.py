from tendergraph.chunking.models import count_tokens
from tendergraph.chunking.structure import chunk_document
from tendergraph.ingestion.parser import assign_heading_paths, parse_document
from tendergraph.ingestion.pipeline import ingest_file
from tendergraph.models import Block, ParsedDocument
from tests.conftest import FIXTURES


def make_doc(blocks):
    assign_heading_paths(blocks)
    return ParsedDocument(doc_id="d", filename="d.pdf", pages=[], blocks=blocks)


def test_fixture_clauses(settings):
    doc = parse_document(FIXTURES / "supply_tender.pdf", "supply", settings)
    chunks = {c.clause_id: c for c in chunk_document(doc, settings)}
    c = chunks["supply::cl_12_1"]
    assert c.page_start == 3 and "0.5%" in c.text and c.clause_number == "12.1"
    assert chunks["supply::cl_1_1"].chunk_type == "definition"
    assert chunks["supply::annex_b"].chunk_type == "table"
    assert chunks["supply::annex_a"].chunk_type == "annex"
    assert "Section 12" in c.embed_text()


def test_chunk_ids_deterministic(settings):
    doc = parse_document(FIXTURES / "works_tender.pdf", "works", settings)
    a = [c.chunk_id for c in chunk_document(doc, settings)]
    assert a == [c.chunk_id for c in chunk_document(doc, settings)]
    assert len(set(a)) == len(a)


def test_long_clause_split_with_overlap(settings):
    text = " ".join(
        f"Sentence number {i} describes obligation {i} of the Contractor." for i in range(200)
    )
    doc = make_doc(
        [Block(type="heading", text="4.1 Long", page=1), Block(type="paragraph", text=text, page=1)]
    )
    chunks = chunk_document(doc, settings)
    assert len(chunks) > 1 and {c.clause_id for c in chunks} == {"d::cl_4_1"}
    assert all(count_tokens(c.text) <= settings.chunk_max_tokens for c in chunks)
    last = chunks[0].text.split(". ")[-1].rstrip(".")
    assert last in chunks[1].text


def test_duplicate_numbers_and_annex_scope(settings):
    doc = make_doc(
        [
            Block(type="heading", text="1.1 Scope", page=1),
            Block(type="paragraph", text="a", page=1),
            Block(type="heading", text="1.1 Scope again", page=2),
            Block(type="paragraph", text="b", page=2),
            Block(type="heading", text="Annex A: Spec", page=3),
            Block(type="heading", text="1.1 Scope", page=3),
            Block(type="paragraph", text="c", page=3),
        ]
    )
    assert [c.clause_id for c in chunk_document(doc, settings)] == [
        "d::cl_1_1",
        "d::cl_1_1__2",
        "d::annex_a_cl_1_1",
    ]


def test_toc_lines_skipped_and_one_line_clause_kept(settings):
    doc = make_doc(
        [
            Block(type="heading", text="2.3 Validity ........ 14", page=1),
            Block(type="heading", text="2.3 Bids shall be valid for 90 days", page=2),
        ]
    )
    chunks = chunk_document(doc, settings)
    assert len(chunks) == 1 and "90 days" in chunks[0].text and chunks[0].page_start == 2


def test_suspicious_isolated(settings):
    doc = ingest_file(FIXTURES / "injection_tender.pdf", settings, "inj")
    chunks = chunk_document(doc, settings)
    assert any(c.suspicious for c in chunks)
    assert all("hidden sentence" not in c.text for c in chunks if not c.suspicious)
    pen = [c for c in chunks if "USD 200" in c.text]
    assert pen and not pen[0].suspicious


def test_fixed_strategy_records_covered_clauses(settings):
    s = settings.model_copy(
        update={"chunk_strategy": "fixed", "chunk_max_tokens": 120, "chunk_overlap_tokens": 20}
    )
    doc = parse_document(FIXTURES / "supply_tender.pdf", "supply", s)
    chunks = chunk_document(doc, s)
    assert any(len(c.covers) > 1 for c in chunks)
    assert any("supply::cl_12_3" in c.clause_ids for c in chunks)


def test_table_summary_and_row_split(settings):
    rows = "\n".join(f"| {i} | some long cell value number {i} |" for i in range(200))
    md = "| id | v |\n|---|---|\n" + rows
    doc = make_doc([Block(type="table", text=md, page=1)])
    chunks = chunk_document(doc, settings, lambda t, p: "a summary")
    assert len(chunks) > 1 and all(
        c.text.startswith("| id | v |") and c.summary == "a summary" for c in chunks
    )
