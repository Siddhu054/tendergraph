"""Neo4j Community store (drop-in alternative; needs `pip install tendergraph[neo4j]`)."""

from __future__ import annotations

from typing import Any

from tendergraph.config import Settings
from tendergraph.graph.cypher_store import CypherGraphStore


class Neo4jGraphStore(CypherGraphStore):
    def __init__(self, settings: Settings, driver: Any | None = None) -> None:
        if driver is None:
            from neo4j import GraphDatabase  # type: ignore[import-not-found,unused-ignore]

            driver = GraphDatabase.driver(
                settings.graph_url, auth=(settings.graph_user, settings.graph_password)
            )
        self._driver = driver
        self._write(
            "CREATE CONSTRAINT tg_id IF NOT EXISTS FOR (n:TGNode) REQUIRE n.id IS UNIQUE", {}
        )
        self._write("CREATE INDEX tg_doc IF NOT EXISTS FOR (n:TGNode) ON (n.doc_id)", {})

    def _read(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        with self._driver.session(default_access_mode="READ") as s:
            return s.execute_read(lambda tx: tx.run(query, params).data())

    def _write(self, query: str, params: dict[str, Any]) -> None:
        with self._driver.session() as s:
            s.run(query, params).consume()

    def _merge_nodes_query(self, label: str) -> str:
        return (
            f"UNWIND $rows AS r MERGE (n:TGNode {{id: r.id}}) SET n:{label}, "
            f"n.doc_id = r.doc_id, n.kind = '{label}', n.name = r.name, n.props_json = r.props"
        )
