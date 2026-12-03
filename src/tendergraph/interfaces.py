"""Provider-neutral interfaces. Concrete classes are wired up in `factory.py`."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

from tendergraph.models import Chunk, Edge, Node, ScoredChunk, SubGraph

T = TypeVar("T", bound=BaseModel)


class LLMUsage(BaseModel):
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: LLMUsage) -> None:
        for name in type(self).model_fields:
            setattr(self, name, getattr(self, name) + getattr(other, name))


class LLMClient(Protocol):
    def complete(self, system: str, user: str, model: str) -> tuple[str, LLMUsage]: ...

    def structured(
        self, system: str, user: str, schema: type[T], model: str
    ) -> tuple[T, LLMUsage]: ...


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance scores in [0, 1], aligned with `texts`."""
        ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk]) -> None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def search_dense(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[ScoredChunk]: ...
    def search_sparse(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[ScoredChunk]: ...
    def get(self, chunk_ids: list[str]) -> list[Chunk]: ...
    def count(self) -> int: ...


class GraphStore(Protocol):
    def upsert_nodes(self, nodes: list[Node]) -> None: ...
    def upsert_edges(self, edges: list[Edge]) -> None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def get_nodes(self, node_ids: list[str]) -> list[Node]: ...
    def neighbors(
        self, node_ids: list[str], edge_types: list[str] | None, depth: int = 1
    ) -> SubGraph: ...
    def find_nodes(
        self,
        text: str,
        node_types: list[str] | None,
        limit: int,
        doc_ids: list[str] | None = None,
    ) -> list[Node]: ...
    def get_clause_chunks(self, clause_ids: list[str]) -> list[str]: ...
    def export_subgraph(self, node_ids: list[str], depth: int) -> dict: ...
    def stats(self) -> dict[str, dict[str, int]]: ...
