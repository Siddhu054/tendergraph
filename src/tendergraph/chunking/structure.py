"""Clause-aware chunking, plus a fixed-size baseline for the ablation study."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from tendergraph.chunking.models import count_tokens
from tendergraph.chunking.numbering import ANNEX_KINDS, NumberedHeading, parse_heading
from tendergraph.config import Settings
from tendergraph.models import Block, Chunk, ChunkType, ParsedDocument

_TOC = re.compile(r"(\.\s?){4,}\s*\d+\s*$|\t\d+\s*$")
_DEFINITION = re.compile(r"[\"“][^\"”]{2,60}[\"”]\s+(means|shall mean|refers to)\b", re.I)


@dataclass
class Unit:
    """Blocks belonging to one clause/annex/section heading."""

    clause_id: str
    number: str
    title: str
    kind: str
    path: list[str]
    blocks: list[Block] = field(default_factory=list)
    heading: Block | None = None


def chunk_document(
    doc: ParsedDocument,
    settings: Settings,
    summarize_table: Callable[[str, list[str]], str] | None = None,
) -> list[Chunk]:
    """Chunk a document with the configured strategy."""
    if settings.chunk_strategy == "fixed":
        return _fixed_chunks(doc, settings)
    chunks: list[Chunk] = []
    for unit in segment_units(doc):
        chunks.extend(_unit_chunks(doc.doc_id, unit, settings, summarize_table))
    for i, c in enumerate(chunks):
        c.order = i
    return chunks


def segment_units(doc: ParsedDocument) -> list[Unit]:
    """Group blocks under their nearest numbered heading and assign unique clause ids."""
    used: dict[str, int] = {}
    annex_prefix = ""
    section_id = ""
    front = Unit(f"{doc.doc_id}::front", "", doc.title, "front", [])
    units, cur = [front], front
    for block in doc.blocks:
        if _TOC.search(block.text) and len(block.text) < 200:
            continue
        head = parse_heading(block.text) if block.type != "table" else None
        if head and not _starts_unit(head, block):
            head = None
        if head and head.kind != "clause" and _local_id(head) == section_id:
            # The same section title again, with slightly different wording, is a page header.
            continue
        if head:
            local = _local_id(head)
            if head.kind != "clause":
                section_id = local
                annex_prefix = f"{local}_" if head.is_annex else ""
            else:
                local = annex_prefix + local
            cid = _unique(f"{doc.doc_id}::{local}", used)
            cur = Unit(cid, head.number, head.title, head.kind, block.heading_path, heading=block)
            units.append(cur)
            if head.body:
                cur.blocks.append(block.model_copy(update={"text": head.body, "type": "paragraph"}))
            elif block.suspicious:
                cur.blocks.append(block)
        elif block.type == "heading":
            # Unnumbered headings ("Instructions to Bidders") open a section of their own.
            slug = re.sub(r"[^a-z0-9]+", "_", block.text.lower()).strip("_")[:40] or "section"
            annex_prefix = ""
            cid = _unique(f"{doc.doc_id}::sec_{slug}", used)
            cur = Unit(cid, "", block.text, "section", block.heading_path)
            units.append(cur)
            if block.suspicious:
                cur.blocks.append(block)
        else:
            cur.blocks.append(block)
    for u in units:
        # A one-line clause ("2.3 Bids shall be valid for 90 days") parses as a bare heading.
        if not u.blocks and u.heading and len(u.title.split()) >= 4:
            u.blocks.append(u.heading.model_copy(update={"text": u.title, "type": "paragraph"}))
    return units


def _starts_unit(head: NumberedHeading, block: Block) -> bool:
    if head.kind != "clause" and block.type == "list_item":
        return False
    # Plain integers start a clause only when titled; "1. Copy of PAN card;" is a list entry.
    if head.kind == "clause" and "." not in head.number:
        return block.type == "heading" or (bool(head.title) and block.type != "list_item")
    return True


def _local_id(head: NumberedHeading) -> str:
    slug = re.sub(r"\W+", "_", head.number.lower())
    return f"cl_{slug}" if head.kind == "clause" else f"{head.kind}_{slug}"


def _unique(cid: str, used: dict[str, int]) -> str:
    used[cid] = used.get(cid, 0) + 1
    return cid if used[cid] == 1 else f"{cid}__{used[cid]}"


def chunk_id_for(doc_id: str, clause_id: str, offset: int, kind: str) -> str:
    return hashlib.sha256(f"{doc_id}|{clause_id}|{kind}|{offset}".encode()).hexdigest()[:24]


def _unit_chunks(
    doc_id: str,
    unit: Unit,
    settings: Settings,
    summarize_table: Callable[[str, list[str]], str] | None,
) -> list[Chunk]:
    out: list[Chunk] = []

    def emit(text: str, blocks: list[Block], ctype: ChunkType, summary: str = "") -> None:
        out.append(
            Chunk(
                chunk_id=chunk_id_for(doc_id, unit.clause_id, len(out), settings.chunk_strategy),
                doc_id=doc_id,
                clause_id=unit.clause_id,
                clause_number=unit.number,
                clause_title=unit.title,
                heading_path=unit.path,
                page_start=min(b.page for b in blocks),
                page_end=max(b.page for b in blocks),
                chunk_type=ctype,
                text=text,
                summary=summary,
                suspicious=any(b.suspicious for b in blocks),
            )
        )

    # Keep flagged text in its own chunk so it never drags clean neighbours out of context.
    run: list[Block] = []

    def flush() -> None:
        if not run:
            return
        ctype: ChunkType = "annex" if unit.kind in ANNEX_KINDS else "clause"
        if unit.kind == "clause" and _DEFINITION.search(" ".join(b.text for b in run)):
            ctype = "definition"
        for text, blocks in _split(run, settings.chunk_max_tokens, settings.chunk_overlap_tokens):
            emit(text, blocks, ctype)
        run.clear()

    for b in unit.blocks:
        if b.type == "table":
            flush()
            summary = (
                "" if b.suspicious or not summarize_table else summarize_table(b.text, unit.path)
            )
            for part in _split_table(b.text, settings.chunk_max_tokens):
                emit(part, [b], "table", summary)
            continue
        if run and run[-1].suspicious != b.suspicious:
            flush()
        run.append(b)
    flush()
    return out


def _split(blocks: list[Block], limit: int, overlap: int) -> list[tuple[str, list[Block]]]:
    """Pack sentences into chunks of at most `limit` tokens with sentence overlap."""
    if sum(count_tokens(b.text) for b in blocks) <= limit:
        return [("\n".join(b.text for b in blocks), list(blocks))]
    sents: list[tuple[str, Block]] = []
    for b in blocks:
        for s in re.split(r"(?<=[.;:!?])\s+", b.text):
            words = s.split()
            while words and count_tokens(" ".join(words)) > limit:
                sents.append((" ".join(words[: limit // 2]), b))
                words = words[limit // 2 :]
            if words:
                sents.append((" ".join(words), b))
    out: list[tuple[str, list[Block]]] = []
    cur: list[tuple[str, Block]] = []
    size = 0
    for s in sents:
        n = count_tokens(s[0])
        if cur and size + n > limit:
            out.append((" ".join(t for t, _ in cur), [b for _, b in cur]))
            tail: list[tuple[str, Block]] = []
            tail_size = 0
            for prev in reversed(cur):
                tail_size += count_tokens(prev[0])
                if tail_size > overlap:
                    break
                tail.insert(0, prev)
            cur = tail
            size = sum(count_tokens(t) for t, _ in cur)
        cur.append(s)
        size += n
    if cur:
        out.append((" ".join(t for t, _ in cur), [b for _, b in cur]))
    return out


def _split_table(md: str, limit: int) -> list[str]:
    """Split a long markdown table by rows, repeating the header."""
    if count_tokens(md) <= limit:
        return [md]
    lines = md.splitlines()
    head, rows = lines[:2], lines[2:]
    parts, cur = [], list(head)
    for r in rows:
        if len(cur) > 2 and count_tokens("\n".join([*cur, r])) > limit:
            parts.append("\n".join(cur))
            cur = list(head)
        cur.append(r)
    parts.append("\n".join(cur))
    return parts


def _fixed_chunks(doc: ParsedDocument, settings: Settings) -> list[Chunk]:
    """Fixed-size baseline: ignores structure.

    `covers` lists every clause a chunk overlaps, so gold clause evidence is scored fairly.
    """
    tagged: list[Block] = []
    owner: list[Unit] = []
    for unit in segment_units(doc):
        for b in unit.blocks:
            tagged.append(b)
            owner.append(unit)
    by_block = {id(b): u for b, u in zip(tagged, owner, strict=True)}
    groups: list[list[Block]] = []
    for b in tagged:
        if groups and groups[-1][-1].suspicious == b.suspicious:
            groups[-1].append(b)
        else:
            groups.append([b])
    out: list[Chunk] = []
    for g in groups:
        for text, blocks in _split(g, settings.chunk_max_tokens, settings.chunk_overlap_tokens):
            unit = by_block[id(blocks[0])]
            out.append(
                Chunk(
                    chunk_id=chunk_id_for(doc.doc_id, "fixed", len(out), "fixed"),
                    doc_id=doc.doc_id,
                    clause_id=unit.clause_id,
                    clause_number=unit.number,
                    clause_title=unit.title,
                    page_start=min(b.page for b in blocks),
                    page_end=max(b.page for b in blocks),
                    text=text,
                    order=len(out),
                    covers=list(dict.fromkeys(by_block[id(b)].clause_id for b in blocks)),
                    suspicious=any(b.suspicious for b in blocks),
                )
            )
    return out
