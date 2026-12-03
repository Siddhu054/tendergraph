"""Stage C: entity resolution."""

from __future__ import annotations

import re

import numpy as np

from tendergraph.interfaces import Embedder

# Roles that tender documents use interchangeably.
PARTY_ALIASES: dict[str, tuple[str, str]] = {}
for _canon, _role, _names in [
    (
        "Contractor",
        "contractor",
        "contractor|supplier|successful bidder|successful tenderer|vendor|service provider|seller",
    ),
    (
        "Purchaser",
        "buyer",
        "purchaser|buyer|employer|client|procuring entity|contracting authority|authority|council|owner",
    ),
    ("Bidder", "bidder", "bidder|tenderer|bidders|tenderers|applicant"),
    ("Guarantor", "guarantor", "guarantor|surety|bank"),
    ("Engineer", "engineer", "engineer|engineer-in-charge|project manager"),
]:
    for _n in _names.split("|"):
        PARTY_ALIASES[_n] = (_canon, _role)


def normalize_name(name: str) -> str:
    n = re.sub(r"\s+", " ", name.strip().lower()).strip(" .,:;\"'")
    return re.sub(r"^(the|a|an|any|each|such|said)\s+", "", n)


def resolve_party(name: str) -> tuple[str, str]:
    """Return (canonical name, role)."""
    n = normalize_name(name)
    if n in PARTY_ALIASES:
        return PARTY_ALIASES[n]
    if n.endswith("s") and n[:-1] in PARTY_ALIASES:
        return PARTY_ALIASES[n[:-1]]
    return n.title(), "other"


def normalize_standard(code: str) -> str:
    """`iso-9001`, `ISO9001` and `ISO 9001` become `ISO 9001`."""
    c = re.sub(r"[\s\-:]+", " ", code.strip().upper())
    return re.sub(r"^([A-Z]+)(\d)", r"\1 \2", c)


def canonical_map(
    names: list[str], embedder: Embedder | None, threshold: float = 0.92
) -> dict[str, str]:
    """Map each name to a canonical one, merging by string then by embedding similarity.

    Names that differ in their digits are never merged.
    """
    by_norm: dict[str, str] = {}
    for n in names:
        by_norm.setdefault(normalize_name(n), n.strip())
    keys = list(by_norm)
    canon = {k: k for k in keys}
    if embedder and len(keys) > 1:
        vecs = np.asarray(embedder.embed_documents(keys))
        sims = vecs @ vecs.T
        for i, k in enumerate(keys):
            for j in range(i):
                if canon[keys[j]] != keys[j]:
                    continue
                if sims[i, j] >= threshold and re.findall(r"\d+", k) == re.findall(r"\d+", keys[j]):
                    canon[k] = keys[j]
                    break
    return {n: by_norm[canon[normalize_name(n)]] for n in names}


def term_pattern(term: str) -> re.Pattern[str]:
    """Case-sensitive whole-term pattern (allowing a plural) for a defined term."""
    return re.compile(rf"(?<!\w){re.escape(term.strip())}(?:s|es)?(?!\w)")
