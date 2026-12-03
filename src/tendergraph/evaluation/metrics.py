"""Retrieval, generation and agreement metrics. Pure functions."""

from __future__ import annotations

import math
from collections.abc import Sequence

Ranking = Sequence[Sequence[str]]  # per rank: the clause ids that the chunk covers


def recall_at_k(ranked: Ranking, gold: Sequence[str], k: int) -> float:
    """Share of gold clauses covered by the top k chunks."""
    if not gold:
        return math.nan
    got = {c for ids in ranked[:k] for c in ids}
    return sum(g in got for g in set(gold)) / len(set(gold))


def mrr(ranked: Ranking, gold: Sequence[str]) -> float:
    for i, ids in enumerate(ranked, 1):
        if set(ids) & set(gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Ranking, gold: Sequence[str], k: int) -> float:
    """Binary nDCG. A gold clause counts once, at its first appearance."""
    if not gold:
        return math.nan
    left = set(gold)
    dcg = 0.0
    for i, ids in enumerate(ranked[:k], 1):
        hits = left & set(ids)
        dcg += len(hits) / math.log2(i + 1)
        left -= hits
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(set(gold))) + 1))
    return min(1.0, dcg / ideal)


def completeness(ranked: Ranking, gold: Sequence[str], k: int) -> float:
    """1 if every gold clause is in the top k, else 0."""
    r = recall_at_k(ranked, gold, k)
    return r if math.isnan(r) else float(r >= 1.0)


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("label lists must be non-empty and equal in length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    pe = sum((list(a).count(x) / n) * (list(b).count(x) / n) for x in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_diff_ci(
    a: Sequence[float], b: Sequence[float], seed: int, n: int = 2000
) -> tuple[float, float] | None:
    """95% CI of mean(b) - mean(a) over paired questions."""
    import random

    if len(a) != len(b) or not a:
        return None
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b, strict=True)]
    means = [sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n)]
    return percentile(means, 2.5) or 0.0, percentile(means, 97.5) or 0.0
