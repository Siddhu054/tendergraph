"""SQLite metadata: documents and their ingestion jobs."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL, error TEXT DEFAULT '',
  pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, flagged INTEGER DEFAULT 0,
  refs_found INTEGER DEFAULT 0, refs_resolved INTEGER DEFAULT 0, updated TEXT NOT NULL
);
"""
_COLUMNS = {
    "filename",
    "status",
    "error",
    "pages",
    "chunks",
    "flagged",
    "refs_found",
    "refs_resolved",
}
ACTIVE = ("queued", "parsing", "indexing", "building_graph")


class MetaDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        # Jobs do not survive a restart; say so instead of showing them as running forever.
        marks = ",".join("?" * len(ACTIVE))
        self._db.execute(
            f"UPDATE documents SET status='failed', error='interrupted by restart' WHERE status IN ({marks})",
            ACTIVE,
        )
        self._db.commit()

    def upsert(self, doc_id: str, **fields: Any) -> None:
        unknown = set(fields) - _COLUMNS
        if unknown:
            raise ValueError(f"unknown columns {unknown}")
        now = datetime.now(UTC).isoformat()
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO documents (doc_id, filename, status, updated) VALUES (?, ?, ?, ?)",
                (doc_id, fields.get("filename", doc_id), fields.get("status", "queued"), now),
            )
            sets = ", ".join(f"{k}=?" for k in fields)
            self._db.execute(
                f"UPDATE documents SET {sets + ', ' if sets else ''}updated=? WHERE doc_id=?",
                (*fields.values(), now, doc_id),
            )
            self._db.commit()

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM documents ORDER BY updated DESC").fetchall()
        return [dict(r) for r in rows]
