"""Chunk model re-export and tokenizer-free token estimates."""

from __future__ import annotations

import re

from tendergraph.models import Chunk

__all__ = ["Chunk", "count_tokens"]


def count_tokens(text: str) -> int:
    """Approximate token count (word pieces and punctuation), without a tokenizer dependency."""
    return sum(1 + len(w) // 8 for w in re.findall(r"\w+|[^\w\s]", text))
