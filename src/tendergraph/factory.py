"""Build concrete components from settings."""

from __future__ import annotations

import logging
from functools import cached_property

from tendergraph.chunking.structure import chunk_document
from tendergraph.config import Settings
from tendergraph.generation.prompts import TABLE_SUMMARY_SYSTEM, sanitize
from tendergraph.graph.builder import BuildReport, GraphBuilder
from tendergraph.graph.extractor import ClauseExtractor
from tendergraph.interfaces import Embedder, GraphStore, LLMClient, Reranker
from tendergraph.llm.cache import LLMCache
from tendergraph.llm.client import LiteLLMClient, LLMError
from tendergraph.models import Chunk, ParsedDocument
from tendergraph.pipeline.graph import QueryPipeline
from tendergraph.retrieval.modes import Retriever

log = logging.getLogger(__name__)


def make_graph_store(settings: Settings) -> GraphStore:
    if settings.graph_backend == "arcadedb":
        from tendergraph.graph.arcade_store import ArcadeGraphStore

        return ArcadeGraphStore(settings)
    if settings.graph_backend == "neo4j":
        from tendergraph.graph.neo4j_store import Neo4jGraphStore

        return Neo4jGraphStore(settings)
    from tendergraph.graph.memory_store import InMemoryGraphStore

    return InMemoryGraphStore(settings.state_dir / "graph.json")


class App:
    """Lazily constructed components, shared by the CLI and the API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @cached_property
    def embedder(self) -> Embedder:
        from tendergraph.indexing.embeddings import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(self.settings.embedding_model)

    @cached_property
    def vectors(self):
        from tendergraph.indexing.qdrant_store import QdrantStore

        return QdrantStore(self.settings, self.embedder)

    @cached_property
    def graph(self) -> GraphStore:
        return make_graph_store(self.settings)

    def graph_or_none(self) -> GraphStore | None:
        """The graph store, or None when it cannot be reached (retried on the next call)."""
        try:
            return self.graph
        except Exception as exc:  # noqa: BLE001
            log.warning("graph store unavailable: %s", type(exc).__name__)
            return None

    @cached_property
    def _reranker(self) -> Reranker:
        from tendergraph.retrieval.rerank import CrossEncoderReranker

        return CrossEncoderReranker(self.settings)

    def reranker(self) -> Reranker | None:
        try:
            return self._reranker
        except Exception as exc:  # noqa: BLE001
            log.warning("reranker unavailable: %s", type(exc).__name__)
            return None

    @cached_property
    def llm(self) -> LLMClient:
        return LiteLLMClient(self.settings, LLMCache(self.settings.state_dir / "llm_cache.db"))

    @property
    def has_extract_llm(self) -> bool:
        return bool(self.settings.llm_provider_model_extract)

    @property
    def has_answer_llm(self) -> bool:
        return bool(self.settings.llm_provider_model_answer)

    def retriever(self) -> Retriever:
        return Retriever(self.settings, self.vectors, self.reranker(), self.graph_or_none())

    def pipeline(self) -> QueryPipeline:
        return QueryPipeline(self.settings, self.retriever(), self.llm)

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        use = self.settings.table_summaries and self.has_extract_llm
        return chunk_document(doc, self.settings, self._summarize_table if use else None)

    def _summarize_table(self, table: str, path: list[str]) -> str:
        user = f"Heading: {sanitize(' > '.join(path))}\n<table>\n{sanitize(table[:6000])}\n</table>"
        try:
            text, _ = self.llm.complete(
                TABLE_SUMMARY_SYSTEM, user, self.settings.llm_provider_model_extract
            )
            return text.strip()
        except LLMError as exc:
            log.warning("table summary failed: %s", exc)
            return ""

    def index_document(self, doc: ParsedDocument) -> list[Chunk]:
        chunks = self.chunk(doc)
        self.vectors.delete_doc(doc.doc_id)
        self.vectors.upsert(chunks)
        return chunks

    def build_graph(self, doc: ParsedDocument, chunks: list[Chunk]) -> BuildReport:
        ex = (
            ClauseExtractor(self.llm, self.settings.llm_provider_model_extract)
            if self.has_extract_llm
            else None
        )
        return GraphBuilder(self.graph, ex, self.embedder).build(doc, chunks)
