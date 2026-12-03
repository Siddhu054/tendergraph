"""Per-page parse confidence, used to route pages to a better parser."""

from __future__ import annotations

import re

_OK = re.compile(r"[\w\s.,;:!?()\[\]{}'\"%&/\\|@#$*+=<>~`^\-‐-…€₹£•]")


def garbled_ratio(text: str) -> float:
    """Share of characters that look like extraction noise."""
    if not text:
        return 0.0
    noise = sum(1 for c in text if c == "�" or not _OK.match(c))
    noise += 6 * len(re.findall(r"\(cid:\d+\)", text))
    return min(1.0, noise / len(text))


def table_sanity(tables: list[str]) -> float:
    """1.0 when markdown tables are rectangular and mostly filled; lower otherwise."""
    if not tables:
        return 1.0
    scores = []
    for md in tables:
        rows = [r for r in md.splitlines() if r.strip().startswith("|")]
        if len(rows) < 2:
            scores.append(0.3)
            continue
        widths = [r.count("|") for r in rows]
        regular = widths.count(max(set(widths), key=widths.count)) / len(widths)
        cells = [c.strip() for r in rows for c in r.strip().strip("|").split("|")]
        filled = sum(1 for c in cells if c) / max(1, len(cells))
        scores.append(regular * min(1.0, filled * 1.5))
    return sum(scores) / len(scores)


def page_confidence(text: str, tables: list[str] | None = None) -> float:
    """Combine text density, garbling and table sanity into a 0..1 score."""
    chars = len(re.sub(r"\s", "", text))
    density = min(1.0, chars / 150)
    clean = max(0.0, 1.0 - 4 * garbled_ratio(text))
    return round(density * clean * (0.6 + 0.4 * table_sanity(tables or [])), 3)
