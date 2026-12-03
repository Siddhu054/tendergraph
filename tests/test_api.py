import io
import time

import pytest
from fastapi.testclient import TestClient

from tendergraph.api.db import MetaDB
from tendergraph.api.deps import RateLimiter
from tendergraph.api.main import create_app
from tendergraph.api.routes_docs import safe_name
from tendergraph.factory import App
from tests.conftest import FIXTURES
from tests.helpers import OverlapReranker, memory_store
from tests.test_pipeline import Q, llm


class FakeApp(App):
    def __init__(self, settings, answer):
        super().__init__(settings)
        self.vectors = memory_store(settings)
        self.embedder = self.vectors.embedder
        self.llm = llm(answer)

    def reranker(self):
        return OverlapReranker()


@pytest.fixture
def client(settings):
    with TestClient(
        create_app(FakeApp(settings, {"answer": "0.5% per week [C1].", "confidence": 1}))
    ) as c:
        yield c


def upload(client, name="supply_tender.pdf"):
    r = client.post(
        "/documents", files=[("files", (name, (FIXTURES / name).read_bytes(), "application/pdf"))]
    )
    assert r.status_code == 202, r.text
    doc_id = r.json()[0]["doc_id"]
    for _ in range(300):
        d = next(x for x in client.get("/documents").json() if x["doc_id"] == doc_id)
        if d["status"] in ("ready", "failed"):
            break
        time.sleep(0.1)
    assert d["status"] == "ready", d
    return doc_id


def test_upload_query_graph_flow(client):
    doc_id = upload(client)
    d = client.get("/documents").json()[0]
    assert d["pages"] == 4 and d["refs_resolved"] == d["refs_found"] > 0
    r = client.post("/query", json={"question": Q, "mode": "graph", "doc_ids": [doc_id]}).json()
    assert r["citations"][0]["doc_id"] == doc_id and r["citations"][0]["page"] >= 1
    assert r["trace"] and r["usage"]["calls"] == 2
    sg = client.get("/graph/subgraph", params={"node_ids": f"{doc_id}::cl_12_1", "depth": 1}).json()
    assert any(link["type"] == "REFERENCES" for link in sg["links"])
    assert client.get("/graph/stats").json()["nodes"]["Clause"] > 10
    assert client.get("/health").json()["status"] == "ok"


def test_injection_report(client):
    doc_id = upload(client, "injection_tender.pdf")
    rep = client.get(f"/documents/{doc_id}/report").json()
    assert any("ignore_instructions" in f["kind"] for f in rep["safety"]) and rep["quality"]


def test_reupload_is_idempotent(client):
    assert upload(client) == upload(client)
    assert len(client.get("/documents").json()) == 1


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("a.exe", b"MZ", 415),
        ("a.pdf", b"not a pdf", 415),
        ("a.pdf", b"%PDF-1.4 broken", 422),
        ("a.docx", b"zip?", 415),
    ],
)
def test_bad_uploads(client, name, data, status):
    r = client.post("/documents", files=[("files", (name, io.BytesIO(data)))])
    assert r.status_code == status and r.json()["error"]["message"]


def test_size_and_page_limits(client):
    s = client.app.state.tg.settings
    s.max_upload_pages = 2
    f = [("files", ("a.pdf", (FIXTURES / "supply_tender.pdf").read_bytes()))]
    assert client.post("/documents", files=f).status_code == 413
    s.max_upload_mb = 0
    assert client.post("/documents", files=f).status_code == 413


def test_error_paths(client):
    assert client.post("/query", json={"question": "x"}).status_code == 422
    assert (
        client.post("/query", json={"question": "valid question", "mode": "nope"}).json()["error"][
            "status"
        ]
        == 422
    )
    assert client.get("/documents/..%2F..%2Fsecret/report").status_code == 404
    assert client.get("/eval/runs/nope").status_code == 404
    assert client.post("/eval/run").status_code == 409
    assert client.get("/eval/runs").json() == []


def test_rate_limit(client):
    client.app.state.tg.limiter.limit = 1
    body = {"question": "valid question", "mode": "hybrid"}
    assert client.post("/query", json=body).status_code == 200
    assert client.post("/query", json=body).status_code == 429
    r = RateLimiter(1)
    assert r.check("a", 0) and not r.check("a", 30) and r.check("a", 61) and r.check("b", 61)


def test_llm_down_is_502(settings):
    from tendergraph.llm.client import LLMError

    def boom(u):
        raise LLMError("x")

    with TestClient(create_app(FakeApp(settings, boom))) as c:
        upload(c)
        assert c.post("/query", json={"question": Q, "mode": "hybrid"}).status_code == 502


def test_without_llm_returns_evidence(settings):
    s = settings.model_copy(
        update={"llm_provider_model_answer": "", "llm_provider_model_extract": ""}
    )
    with TestClient(create_app(FakeApp(s, {}))) as c:
        upload(c)
        r = c.post("/query", json={"question": Q}).json()
        assert r["evidence"] and r["mode"] == "graph" and "No answer model" in r["warnings"][-1]


def test_interrupted_jobs_marked_failed(tmp_path):
    MetaDB(tmp_path / "m.db").upsert("d", status="parsing")
    assert MetaDB(tmp_path / "m.db").get("d")["status"] == "failed"


def test_safe_name():
    assert safe_name("../../etc/pass wd.PDF") == "pass_wd.pdf"
    assert safe_name("..\\..\\x.docx") == "x.docx"
