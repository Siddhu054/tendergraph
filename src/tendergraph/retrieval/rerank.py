"""Mode 3: cross-encoder reranking."""

from __future__ import annotations

from tendergraph.config import Settings
from tendergraph.interfaces import Reranker
from tendergraph.models import Evidence


class CrossEncoderReranker:
    """Open cross-encoder (bge-reranker family by default)."""

    def __init__(self, settings: Settings) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(settings.reranker_model, max_length=settings.rerank_max_length)
        self._batch = settings.rerank_batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import torch

        # Force a sigmoid: the default activation differs between models.
        raw = self._model.predict(
            [(query, t) for t in texts],
            batch_size=self._batch,
            show_progress_bar=False,
            activation_fn=torch.nn.Sigmoid(),
        )
        return [float(x) for x in raw]


def rerank_text(e: Evidence) -> str:
    return "\n".join(p for p in (" > ".join(e.heading_path), e.text) if p)


def rerank(reranker: Reranker, query: str, evidence: list[Evidence], k: int) -> list[Evidence]:
    """Replace scores with cross-encoder scores and keep the best `k`."""
    scores = reranker.score(query, [rerank_text(e) for e in evidence])
    out = [e.model_copy(update={"score": s}) for e, s in zip(evidence, scores, strict=True)]
    out.sort(key=lambda e: (-e.score, e.chunk_id))
    return out[:k]
