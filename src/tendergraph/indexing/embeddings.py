"""Dense embedders."""

from __future__ import annotations

import hashlib
import re

import numpy as np


class SentenceTransformerEmbedder:
    """Local open model through sentence-transformers (bge family by default)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        if self._model.max_seq_length is None or self._model.max_seq_length > 1024:
            self._model.max_seq_length = 1024  # clause chunks are at most ~600 tokens
        # bge v1.5 English models expect an instruction on queries; bge-m3 does not.
        self._prefix = (
            "Represent this sentence for searching relevant passages: "
            if re.search(r"bge-(small|base|large)-en", model_name)
            else ""
        )

    @property
    def dim(self) -> int:
        return len(self.embed_query("x"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([self._prefix + text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words embedder for offline tests. Not for real use."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        v = np.zeros(self._dim)
        for w in re.findall(r"[a-z0-9.%]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self._dim] += 1.0
        v = np.sqrt(v)
        return (v / (np.linalg.norm(v) or 1.0)).tolist()
