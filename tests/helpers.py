"""Offline fakes used across tests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

from qdrant_client import QdrantClient

from tendergraph.config import Settings
from tendergraph.indexing.embeddings import HashingEmbedder
from tendergraph.indexing.qdrant_store import QdrantStore
from tendergraph.interfaces import LLMUsage

STOP = set(
    "the a an of to in is and or for if what which by be on as shall any this that it are how".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def _sparse(text: str) -> tuple[list[int], list[float]]:
    d: dict[int, float] = {}
    for w in words(text):
        i = int(hashlib.md5(w.encode()).hexdigest()[:7], 16)
        d[i] = 1.0
    return list(d), list(d.values())


def memory_store(settings: Settings) -> QdrantStore:
    return QdrantStore(
        settings,
        HashingEmbedder(),
        client=QdrantClient(":memory:"),
        sparse_docs=lambda ts: [_sparse(t) for t in ts],
        sparse_query=_sparse,
    )


class OverlapReranker:
    """Scores by the share of query words present in the text."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(words(query))
        return [len(q & set(words(t))) / max(1, len(q)) for t in texts]


class FakeLLM:
    """Routes structured calls to per-schema handlers: {"SchemaName": fn(user) -> dict}."""

    def __init__(self, handlers: dict[str, Callable[[str], Any]] | None = None) -> None:
        self.handlers = handlers or {}
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, system: str, user: str, model: str):
        self.calls.append(("complete", system, user))
        fn = self.handlers.get("complete", lambda u: "summary")
        return fn(user), LLMUsage(calls=1, prompt_tokens=10, completion_tokens=5)

    def structured(self, system: str, user: str, schema, model: str):
        self.calls.append((schema.__name__, system, user))
        fn = self.handlers.get(schema.__name__, lambda u: {})
        data = fn(user)
        return schema.model_validate_json(json.dumps(data)), LLMUsage(
            calls=1, prompt_tokens=10, completion_tokens=5
        )
