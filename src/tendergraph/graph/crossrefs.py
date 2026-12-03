"""Stage A: deterministic cross-reference detection and resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tendergraph.chunking.numbering import ANNEX_KINDS, normalize_kind, normalize_number
from tendergraph.models import Node

_NUM = r"(?:\d{1,3}(?:\.\d{1,3})*|[IVXL]+|[A-Z])(?:\s?\([a-z0-9]{1,4}\))*(?![\w%])"
_REF = re.compile(
    r"\b(?P<kind>sub-?clauses?|clauses?|sections?|articles?|paragraphs?|annex(?:es|ures?)?|"
    r"appendi(?:x|ces)|schedules?|attachments?|ITB|ITT|GCC|SCC|PCC|GC|SC)\b"
    r"(?:\s+(?:no\.?|number|clauses?))?[\s\-–:]{1,3}"
    rf"(?P<nums>{_NUM}(?:\s*(?:,|and|or|&|,\s*and|to)\s*{_NUM})*)",
    re.IGNORECASE,
)
# "Section 5 of the Companies Act" points outside the tender.
_EXTERNAL = re.compile(
    r"^\s*(?:\([a-z0-9]+\)\s*)*(?:of|under|in)\s+(?:the\s+)?(?:[\w&,.'\-]+\s+){0,6}?"
    r"(?:act|rules|code|ordinance|constitution|directive|regulations?|law|convention)\b",
    re.IGNORECASE,
)
_SCOPE = re.compile(
    r"^\s*(?:of|in|to)\s+(?:the\s+)?(annex(?:ure)?|appendix|schedule|section|article|part)"
    r"[\s\-]+([IVXLC]+|\d+|[A-Z])\b",
    re.IGNORECASE,
)
_SCOPE_NAME = re.compile(
    r"^\s*(?:of|in)\s+(?:the\s+)?(ITB|ITT|GCC|SCC|PCC|general conditions|special conditions|"
    r"particular conditions|instructions to bidders|instructions to tenderers)\b",
    re.IGNORECASE,
)
_ABBR = {
    "ITB": "instructions to bidders",
    "ITT": "instructions to tenderers",
    "GCC": "general conditions",
    "GC": "general conditions",
    "SCC": "special conditions",
    "SC": "special conditions",
    "PCC": "particular conditions",
}
_CLAUSE_LIKE = {"clause", "subclause", "paragraph"}


@dataclass(frozen=True)
class RefMention:
    kind: str
    number: str
    text: str
    relation: str  # REFERENCES | OVERRIDES | SUBJECT_TO_CLAUSE
    scope: tuple[str, str] | None = None  # e.g. ("annex", "B") or ("name", "general conditions")


def _singular(kind: str) -> str:
    k = kind.lower().replace("-", "")
    irregular = {"appendices": "appendix", "annexes": "annex", "annexures": "annex"}
    k = irregular.get(k, k)
    return normalize_kind(k[:-1] if k.endswith("s") else k)


def detect_references(text: str) -> list[RefMention]:
    """Find every internal cross-reference in `text` (external statute references are skipped)."""
    out: list[RefMention] = []
    for m in _REF.finditer(text):
        raw_kind = m.group("kind")
        before, after = (
            text[max(0, m.start() - 40) : m.start()].lower(),
            text[m.end() : m.end() + 90],
        )
        if raw_kind.upper() in _ABBR:
            # Abbreviations must be written in capitals to avoid matching ordinary words.
            if not raw_kind.isupper():
                continue
            kind: str = "clause"
            scope: tuple[str, str] | None = ("name", _ABBR[raw_kind])
        else:
            kind, scope = _singular(raw_kind), None
            if _EXTERNAL.match(after):
                continue
            if sm := _SCOPE.match(after):
                scope = (normalize_kind(sm.group(1)), normalize_number(sm.group(2)))
            elif sm := _SCOPE_NAME.match(after):
                scope = ("name", _ABBR.get(sm.group(1).upper(), sm.group(1).lower()))
        if re.search(r"notwithstanding\b[^.;]{0,25}$", before):
            relation = "OVERRIDES"
        elif re.search(r"subject to\b[^.;]{0,25}$", before):
            relation = "SUBJECT_TO_CLAUSE"
        else:
            relation = "REFERENCES"
        for num in re.findall(_NUM, m.group("nums")):
            base = re.sub(r"\s?\([a-z0-9]+\)", "", num, flags=re.I)
            # IGNORECASE lets single lower-case letters through ("section a ..."): drop them.
            if base.isalpha() and not base.isupper():
                continue
            if base.isalpha() and kind in _CLAUSE_LIKE:
                continue
            out.append(RefMention(kind, normalize_number(base), m.group(0), relation, scope))
    return list(dict.fromkeys(out))


class ReferenceResolver:
    """Resolve mentions to Clause/Section/Annex nodes of one document."""

    def __init__(self, nodes: list[Node]) -> None:
        self._by_key: dict[tuple[str, str], list[Node]] = {}
        # Units inside each section/annex: the real section owns many, a listing owns none.
        self._size: dict[str, int] = {}
        for n in nodes:
            scope = str(n.props.get("scope", ""))
            self._size[scope] = self._size.get(scope, 0) + 1
            self._size[n.id] = self._size.get(n.id, 0) + len(n.props.get("chunk_ids") or [])
        for n in nodes:
            kind = n.props.get("unit_kind", "")
            number = n.props.get("number", "")
            if number:
                self._by_key.setdefault((kind, normalize_number(number)), []).append(n)

    def resolve(self, ref: RefMention, source: Node) -> tuple[Node, float] | None:
        """Return (target, confidence), or None when the reference has no target."""
        for kinds, conf in self._kind_order(ref.kind):
            for number, penalty in self._number_order(ref.number, ref.kind):
                hits = [n for k in kinds for n in self._by_key.get((k, number), [])]
                if hits:
                    best, certain = self._pick(hits, ref, source)
                    return best, round(conf * penalty * (1.0 if certain else 0.7), 2)
        return None

    @staticmethod
    def _kind_order(kind: str) -> list[tuple[list[str], float]]:
        if kind in _CLAUSE_LIKE:
            return [(["clause"], 1.0), (["section", "article"], 0.8)]
        if kind in ANNEX_KINDS:
            others = sorted(ANNEX_KINDS - {kind, "annexure"})
            return [([kind], 1.0), (others, 0.7)]
        return [([kind], 1.0), (["section", "article", "part", "chapter"], 0.8), (["clause"], 0.8)]

    @staticmethod
    def _number_order(number: str, kind: str) -> list[tuple[str, float]]:
        out = [(number, 1.0)]
        # "12.1.4" with no such heading still points into 12.1.
        while "." in number and number.count(".") > 1:
            number = number.rsplit(".", 1)[0]
            out.append((number, 0.8))
        return out

    def _pick(self, hits: list[Node], ref: RefMention, source: Node) -> tuple[Node, bool]:
        if len(hits) == 1:
            return hits[0], True
        if ref.scope:
            kind, value = ref.scope
            for h in hits:
                path = " > ".join(h.props.get("heading_path") or []).lower()
                if kind == "name" and value in path:
                    return h, True
                if kind != "name" and re.search(
                    rf"\b{kind}(?:ure)?[\s\-]+{re.escape(value.lower())}\b", path
                ):
                    return h, True
        if ref.kind not in _CLAUSE_LIKE:
            ranked = sorted(hits, key=lambda h: -self._size.get(h.id, 0))
            a, b = (self._size.get(h.id, 0) for h in ranked[:2])
            return ranked[0], a >= 2 * b and a > 0
        same = [h for h in hits if h.props.get("scope") == source.props.get("scope")]
        if len(same) == 1:
            return same[0], True
        pool = same or hits
        here = int(source.props.get("order", 0))
        return min(pool, key=lambda h: abs(int(h.props.get("order", 0)) - here)), False
