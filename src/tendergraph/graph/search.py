"""Name matching shared by all graph stores."""

from __future__ import annotations

import re

from tendergraph.graph.schema import node_name
from tendergraph.models import Node

_STOP = set(
    "the a an of to in is and or for if what which who whom whose by be on as shall any this that it are "
    "how does do did with at from was were will can may must when where there under per each all not no "
    "clause section annex contract tender bid document documents apply applies".split()
)


def tokens(text: str) -> set[str]:
    """Content tokens with a light plural stem."""
    out = set()
    for w in re.findall(r"[a-z0-9.%]+", text.lower()):
        w = w.strip(".")
        if len(w) < 3 or w in _STOP:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def rank_nodes(text: str, pool: list[Node], limit: int) -> list[Node]:
    """Nodes whose name is mostly contained in `text` (or vice versa), best first."""
    q = tokens(text)
    if not q:
        return []
    scored = []
    for n in pool:
        name = tokens(node_name(n))
        if not name:
            continue
        common = len(q & name)
        # Either the name appears in a longer question, or a short search appears in a long name.
        cover = max(common / len(name), common / len(q) if len(q) <= 3 else 0.0)
        if cover >= 0.6:
            scored.append((-cover, -common, n.id, n))
    scored.sort(key=lambda s: s[:3])
    return [s[3] for s in scored[:limit]]
