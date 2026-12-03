"""Download public tender PDFs from the UK Contracts Finder OCDS API (Open Government Licence v3).

Keeps at most one document per notice: 12-150 pages that contain internal cross-references.
Files go to data/raw (gitignored); their origin is recorded in data/sources.csv.
"""

from __future__ import annotations

import csv
import re
import sys
import time
from datetime import date
from pathlib import Path

import httpx
import pymupdf

from tendergraph.graph.crossrefs import detect_references
from tendergraph.ingestion.pipeline import make_doc_id

API = "https://www.contractsfinder.service.gov.uk/Published/Notices/OCDS/Search"
EXTRA = [
    (
        "https://documents1.worldbank.org/curated/en/323361581052752931/pdf/Standard-Bidding-Documents-Procurement-of-Works.pdf",
        "Standard Bidding Documents: Procurement of Works",
        "World Bank",
        "World Bank public document; see its terms of use",
        450,
    ),
]
FIELDS = ["doc_id", "filename", "title", "issuer", "source_url", "license_note", "retrieved_on"]
RAW, CSV = Path("data/raw"), Path("data/sources.csv")
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 36
MIN_PAGES, MAX_PAGES, MIN_REFS = 12, 150, 8


def qualifies(data: bytes, max_pages: int) -> bool:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass or not MIN_PAGES <= pdf.page_count <= max_pages:
                return False
            text = "\n".join(p.get_text() for p in pdf)
    except Exception:  # noqa: BLE001 - unreadable downloads are skipped
        return False
    return len(detect_references(text)) >= MIN_REFS


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(CSV.open(encoding="utf-8", newline=""))) if CSV.exists() else []
    seen = {r["source_url"] for r in rows}
    client = httpx.Client(
        timeout=60, follow_redirects=True, headers={"User-Agent": "public-tender-research/1.0"}
    )

    def save(url: str, title: str, issuer: str, note: str, max_pages: int = MAX_PAGES) -> bool:
        if url in seen:
            return False
        seen.add(url)
        time.sleep(1)
        try:
            r = client.get(url)
        except httpx.HTTPError:
            return False
        if r.status_code != 200 or len(r.content) > 25_000_000 or not qualifies(r.content, max_pages):
            return False
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40]
        path = RAW / f"{slug}.pdf"
        if path.exists():
            return False
        path.write_bytes(r.content)
        rows.append(
            dict(zip(FIELDS, [make_doc_id(path), path.name, title, issuer, url, note, date.today().isoformat()], strict=True))
        )
        with CSV.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(len(rows), path.name, flush=True)
        return True

    for url, title, issuer, note, pages in EXTRA:
        save(url, title, issuer, note, pages)
    for year, month in [(y, m) for y in (2025, 2024) for m in range(1, 13)]:
        end = f"{year}-{month + 1:02d}-01" if month < 12 else f"{year + 1}-01-01"
        url: str | None = (
            f"{API}?stages=tender&limit=100&publishedFrom={year}-{month:02d}-01T00:00:00"
            f"&publishedTo={end}T00:00:00"
        )
        pages_read = 0
        while url and pages_read < 4 and len(rows) < TARGET:
            time.sleep(2)
            r = client.get(url)
            if r.status_code != 200:
                break
            body = r.json()
            pages_read += 1
            for rel in body["releases"]:
                if len(rows) >= TARGET:
                    break
                tender = rel["tender"]
                issuer = (rel.get("buyer") or {}).get("name", "")
                tried = 0
                for d in tender.get("documents", []):
                    if d.get("format") != "application/pdf" or d.get("documentType") == "illustration":
                        continue
                    tried += 1
                    if tried > 4 or save(d["url"], tender["title"].strip(), issuer, "Open Government Licence v3.0"):
                        break
            url = (body.get("links") or {}).get("next")
        if len(rows) >= TARGET:
            break
    print("total", len(rows))


if __name__ == "__main__":
    main()
