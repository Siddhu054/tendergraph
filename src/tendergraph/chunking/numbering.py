"""Recognise clause-numbered headings such as `14.2 Liquidated Damages` or `Annex III`."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NAMED = re.compile(
    r"^(?P<kind>section|article|annex|annexure|appendix|schedule|part|chapter|attachment)"
    r"[\s\-:]+(?P<num>[IVXLC]+|\d+(?:\.\d+)*|[A-Z])\b(?P<rest>.*)$",
    re.IGNORECASE,
)
_CLAUSE = re.compile(
    r"^(?:sub-?)?clause\s+(?P<num>\d+(?:\.\d+)*)\b[\s.:\-–—]*(?P<rest>.*)$", re.IGNORECASE
)
_DECIMAL = re.compile(r"^(?P<num>\d{1,3}(?:\.\d{1,3})+)\.?\s+(?P<rest>\S.*)$")
_INTEGER = re.compile(r"^(?P<num>\d{1,2})\.\s+(?P<rest>[A-Z].*)$")

ANNEX_KINDS = {"annex", "annexure", "appendix", "schedule", "attachment"}
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


@dataclass(frozen=True)
class NumberedHeading:
    kind: str  # clause | section | article | annex | ...
    number: str
    title: str
    body: str  # text that follows the title on the same line, if any
    level: int

    @property
    def is_annex(self) -> bool:
        return self.kind in ANNEX_KINDS


def normalize_kind(kind: str) -> str:
    k = kind.lower()
    return "annex" if k == "annexure" else k


def roman_to_int(value: str) -> int | None:
    """Return the integer value of a Roman numeral, or None if not one."""
    value = value.upper()
    if not value or any(c not in _ROMAN for c in value):
        return None
    total = 0
    for i, ch in enumerate(value):
        v = _ROMAN[ch]
        total += -v if i + 1 < len(value) and v < _ROMAN[value[i + 1]] else v
    return total


def normalize_number(number: str) -> str:
    """Canonical form so that `Annex III` and `Annex 3` compare equal."""
    n = number.strip().strip(".").upper()
    # A lone C/L/D is far more often a letter label ("Appendix C") than a numeral.
    if n in {"C", "L"}:
        return n
    roman = roman_to_int(n)
    return str(roman) if roman is not None else n


def _clean(rest: str) -> str:
    return rest.strip().lstrip(".:-–— ").strip()


_SENTENCE = re.compile(
    r"\b(shall|must|may|will|should|is|are|has|have|means)\b|^(The|If|In|Any|All|Each|No|Unless|Where|When)\b"
)


def looks_like_title(text: str) -> bool:
    """A short noun phrase, as opposed to the first (possibly wrapped) line of a sentence."""
    return (
        len(text) <= 90
        and len(text.split()) <= 10
        and not text.endswith((".", ";", ","))
        and not _SENTENCE.search(text)
    )


def _split_title(rest: str) -> tuple[str, str]:
    """Split `Title. Body text...` into a short title and remaining body."""
    rest = _clean(rest)
    if looks_like_title(rest):
        return rest, ""
    m = re.match(r"^([A-Z][^.:;]{2,70})[.:]\s+(\S.*)$", rest, re.DOTALL)
    if m and len(m.group(1).split()) <= 9:
        return m.group(1).strip(), m.group(2).strip()
    return "", rest


def parse_heading(text: str) -> NumberedHeading | None:
    """Parse a line as a numbered heading/clause start, or return None."""
    line = text.strip()
    if not line or len(line) > 4000:
        return None
    m = _NAMED.match(line)
    if m:
        kind = m.group("kind").lower()
        rest = m.group("rest")
        # "Section 5 of the Act applies" is prose, not a heading.
        if re.search(r"of (the|this)\s+(regulations?|act|law|rules|code)", rest, re.I):
            return None
        looks_like_title = not rest.strip() or bool(
            re.match(r"^\s*[:.\-–—(]", rest) or re.match(r"^\s+[A-Z]", rest)
        )
        if len(line) <= 140 and looks_like_title and not line.endswith((";", ",")):
            return NumberedHeading(
                normalize_kind(kind),
                normalize_number(m.group("num")),
                _clean(rest),
                "",
                1,
            )
        return None
    m = _CLAUSE.match(line)
    if m:
        rest = m.group("rest")
        if rest and not rest[0].isupper():
            return None
        title, body = _split_title(rest)
        return NumberedHeading("clause", m.group("num"), title, body, m.group("num").count(".") + 2)
    m = _DECIMAL.match(line) or _INTEGER.match(line)
    if m:
        rest = m.group("rest")
        # Measurements and money ("2.5 percent of ...") start lower-case or with a digit.
        if not rest[0].isupper() and rest[0] not in "\"'(“":
            return None
        title, body = _split_title(rest)
        return NumberedHeading("clause", m.group("num"), title, body, m.group("num").count(".") + 2)
    return None
