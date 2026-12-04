from tendergraph.config import Settings


def test_env_overrides_and_empty_ignored(monkeypatch):
    monkeypatch.setenv("GRAPH_EXPAND_HOPS", "3")
    monkeypatch.setenv("QDRANT_URL", "")
    s = Settings(_env_file=None)
    assert s.graph_expand_hops == 3
    assert s.qdrant_url.startswith("http")


def test_edge_type_list():
    assert Settings(_env_file=None).edge_type_list is None
    s = Settings(_env_file=None, graph_edge_types="REFERENCES, DEFINES")
    assert s.edge_type_list == ["REFERENCES", "DEFINES"]


def test_env_example_has_no_inline_comments():
    # docker compose `env_file` keeps "  # comment" as part of the value.
    from pathlib import Path

    text = (Path(__file__).parent.parent / ".env.example").read_text(encoding="utf-8")
    bad = [ln for ln in text.splitlines() if "=" in ln and not ln.startswith("#") and "#" in ln]
    assert bad == []
