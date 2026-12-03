"""ArcadeDB store over its HTTP API."""

from __future__ import annotations

from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from tendergraph.config import Settings
from tendergraph.graph.cypher_store import CypherGraphStore
from tendergraph.graph.schema import EDGE_TYPES, NODE_TYPES


class GraphStoreError(RuntimeError):
    """The graph database rejected a request."""


class ArcadeGraphStore(CypherGraphStore):
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.db = settings.graph_database
        self._http = client or httpx.Client(
            base_url=settings.graph_url,
            auth=(settings.graph_user, settings.graph_password),
            timeout=settings.store_timeout_s,
        )
        self._ensure_schema()

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.3, max=3),
        reraise=True,
    )
    def _post(self, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        r = self._http.post(path, json=body)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail") or r.json().get("error") or ""
            except ValueError:
                detail = ""
            raise GraphStoreError(f"ArcadeDB HTTP {r.status_code}: {str(detail)[:300]}")
        result = r.json().get("result", [])
        return result if isinstance(result, list) else []

    def _read(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        # The /query endpoint only accepts idempotent statements.
        return self._post(
            f"/api/v1/query/{self.db}",
            {"language": "opencypher", "command": query, "params": params, "limit": 100000},
        )

    def _write(self, query: str, params: dict[str, Any]) -> None:
        self._post(
            f"/api/v1/command/{self.db}",
            {"language": "opencypher", "command": query, "params": params},
        )

    def _sql(self, command: str) -> None:
        self._post(f"/api/v1/command/{self.db}", {"language": "sql", "command": command})

    def _ensure_schema(self) -> None:
        r = self._http.get(f"/api/v1/exists/{self.db}")
        if r.status_code >= 400:
            raise GraphStoreError(
                f"ArcadeDB HTTP {r.status_code} (check GRAPH_USER/GRAPH_PASSWORD)"
            )
        if not r.json().get("result"):
            self._post("/api/v1/server", {"command": f"create database {self.db}"})
        self._sql("CREATE VERTEX TYPE TGNode IF NOT EXISTS")
        for prop in ("id", "doc_id", "kind", "name", "props_json"):
            self._sql(f"CREATE PROPERTY TGNode.{prop} IF NOT EXISTS STRING")
        self._sql("CREATE INDEX IF NOT EXISTS ON TGNode (id) UNIQUE")
        self._sql("CREATE INDEX IF NOT EXISTS ON TGNode (doc_id) NOTUNIQUE")
        for t in NODE_TYPES:
            self._sql(f"CREATE VERTEX TYPE `{t}` IF NOT EXISTS EXTENDS TGNode")
        for t in EDGE_TYPES:
            self._sql(f"CREATE EDGE TYPE `{t}` IF NOT EXISTS")

    def _merge_nodes_query(self, label: str) -> str:
        return (
            f"UNWIND $rows AS r MERGE (n:{label} {{id: r.id}}) "
            f"SET n.doc_id = r.doc_id, n.kind = '{label}', n.name = r.name, n.props_json = r.props"
        )
