"""Ingest files into `data/processed/<doc_id>.json`."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from pathlib import Path

from tendergraph.config import Settings
from tendergraph.ingestion.parser import parse_document
from tendergraph.ingestion.safety import find_hidden_text, screen_blocks
from tendergraph.models import ParsedDocument

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".docx"}


def make_doc_id(path: Path) -> str:
    """Stable id from the file name and content, safe for paths and database keys."""
    slug = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")[:40] or "doc"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:6]
    return f"{slug}_{digest}"


def load_sources(settings: Settings) -> dict[str, dict[str, str]]:
    path = settings.data_dir / "sources.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["filename"]: row for row in csv.DictReader(fh)}


def ingest_file(path: Path, settings: Settings, doc_id: str | None = None) -> ParsedDocument:
    """Parse, screen and persist one document."""
    doc = parse_document(path, doc_id or make_doc_id(path), settings)
    hidden = find_hidden_text(path) if path.suffix.lower() == ".pdf" else []
    doc.safety_report = screen_blocks(doc.blocks, hidden)
    doc.tables = [b for b in doc.blocks if b.type == "table"]
    src = load_sources(settings).get(path.name, {})
    doc.title = src.get("title") or doc.title
    doc.issuer = src.get("issuer") or ""
    doc.source_url = src.get("source_url") or ""
    save_processed(doc, settings)
    log.info(
        "ingested %s: %d pages, %d blocks, %d safety findings",
        doc.doc_id,
        len(doc.pages),
        len(doc.blocks),
        len(doc.safety_report),
    )
    return doc


def save_processed(doc: ParsedDocument, settings: Settings) -> None:
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out = settings.processed_dir / f"{doc.doc_id}.json"
    out.write_text(doc.model_dump_json(indent=1), encoding="utf-8")


def load_processed(settings: Settings) -> list[ParsedDocument]:
    return [
        ParsedDocument.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(settings.processed_dir.glob("*.json"))
    ]
