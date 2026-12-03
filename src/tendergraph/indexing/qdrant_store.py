"""Qdrant store with named dense and BM25 sparse vectors."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from tendergraph.config import Settings
from tendergraph.interfaces import Embedder
from tendergraph.models import Chunk, ScoredChunk

BATCH = 64
SparseVec = tuple[list[int], list[float]]


@lru_cache(maxsize=1)
def _bm25():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding("Qdrant/bm25")


def bm25_document(texts: list[str]) -> list[SparseVec]:
    return [(e.indices.tolist(), e.values.tolist()) for e in _bm25().embed(texts)]


def bm25_query(text: str) -> SparseVec:
    e = next(iter(_bm25().query_embed(text)))
    return e.indices.tolist(), e.values.tolist()


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        client: QdrantClient | None = None,
        sparse_docs: Callable[[list[str]], list[SparseVec]] = bm25_document,
        sparse_query: Callable[[str], SparseVec] = bm25_query,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self._sparse_docs = sparse_docs
        self._sparse_query = sparse_query
        self.local = settings.qdrant_url == "local"
        if client is not None:
            self.client = client
        elif self.local:
            path = settings.state_dir / "qdrant"
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
        else:
            self.client = QdrantClient(
                url=settings.qdrant_url, timeout=int(settings.store_timeout_s)
            )
        self.name = settings.qdrant_collection
        self._ensured = False

    def ensure_collection(self) -> None:
        if self._ensured:
            return
        dim = self.embedder.dim
        if not self.client.collection_exists(self.name):
            self.client.create_collection(
                self.name,
                vectors_config={
                    "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            if not self.local:
                for f in ("doc_id", "clause_id", "chunk_type"):
                    self.client.create_payload_index(self.name, f, models.PayloadSchemaType.KEYWORD)
        else:
            vectors: Any = self.client.get_collection(self.name).config.params.vectors
            if vectors["dense"].size != dim:
                raise RuntimeError(
                    f"Collection '{self.name}' holds {vectors['dense'].size}-d vectors but the "
                    f"embedding model gives {dim}. Set QDRANT_COLLECTION to a new name and re-index."
                )
        self._ensured = True

    def upsert(self, chunks: list[Chunk]) -> None:
        self.ensure_collection()
        for i in range(0, len(chunks), BATCH):
            batch = chunks[i : i + BATCH]
            texts = [c.embed_text(self.settings.chunk_prepend_heading) for c in batch]
            dense = self.embedder.embed_documents(texts)
            sparse = self._sparse_docs(texts)
            self.client.upsert(
                self.name,
                [
                    models.PointStruct(
                        id=point_id(c.chunk_id),
                        vector={
                            "dense": d,
                            "sparse": models.SparseVector(indices=s[0], values=s[1]),
                        },
                        payload=c.model_dump(),
                    )
                    for c, d, s in zip(batch, dense, sparse, strict=True)
                ],
            )

    def delete_doc(self, doc_id: str) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete(
                self.name, models.FilterSelector(filter=self._filter([doc_id]) or models.Filter())
            )

    def search_dense(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[ScoredChunk]:
        return self._search(self.embedder.embed_query(query), "dense", k, doc_ids)

    def search_sparse(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[ScoredChunk]:
        idx, val = self._sparse_query(query)
        return self._search(models.SparseVector(indices=idx, values=val), "sparse", k, doc_ids)

    def _search(self, vec: Any, using: str, k: int, doc_ids: list[str] | None) -> list[ScoredChunk]:
        self.ensure_collection()
        res = self.client.query_points(
            self.name, query=vec, using=using, limit=k, query_filter=self._filter(doc_ids)
        )
        return [
            ScoredChunk(chunk=Chunk.model_validate(p.payload), score=p.score) for p in res.points
        ]

    @staticmethod
    def _filter(doc_ids: list[str] | None) -> models.Filter | None:
        if not doc_ids:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))]
        )

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        self.ensure_collection()
        found: dict[str, Chunk] = {}
        for ids in _batched(chunk_ids, 200):
            for r in self.client.retrieve(self.name, [point_id(c) for c in ids]):
                chunk = Chunk.model_validate(r.payload)
                found[chunk.chunk_id] = chunk
        return [found[c] for c in chunk_ids if c in found]

    def count(self) -> int:
        if not self.client.collection_exists(self.name):
            return 0
        return self.client.count(self.name).count


def _batched(items: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]
