"""Download public bidding documents through the World Bank Documents & Reports API.

Keeps distinct titles with 12-420 pages that contain internal cross-references. Files go to data/raw
(gitignored); their origin is recorded in data/sources.csv. Usage: collect_public_tenders.py [target]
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

API = "https://search.worldbank.org/api/v3/wds"
QUERIES = [
    "standard bidding documents",
    "request for bids standard procurement document",
    "request for proposals standard document",
    "bidding document goods",
    "request for proposals works",
    "framework agreement request for bids",
    "information systems request for proposals",
    "prequalification document initial selection",
]
WANTED = re.compile(
    r"bidding doc|request for (bids|proposals)|prequalification doc|initial selection", re.I
)
UNWANTED = re.compile(r"plan\b|guidance|evaluation form|inspection|agreement -|conformed", re.I)
FIELDS = ["doc_id", "filename", "title", "issuer", "source_url", "license_note", "retrieved_on"]
NOTE = "World Bank public document (Access to Information Policy); see worldbank.org terms"
RAW, CSV = Path("data/raw"), Path("data/sources.csv")
MIN_PAGES, MAX_PAGES, MIN_REFS = 12, 420, 20


def qualifies(data: bytes) -> bool:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass or not MIN_PAGES <= pdf.page_count <= MAX_PAGES:
                return False
            text = "\n".join(p.get_text() for p in pdf)
    except Exception:  # noqa: BLE001 - unreadable downloads are skipped
        return False
    return len(detect_references(text)) >= MIN_REFS


def norm(title: str) -> str:
    return re.sub(r"[^a-z]+", " ", title.lower()).strip()


def main() -> None:
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    RAW.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if CSV.exists():
        with CSV.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    titles = {norm(r["title"]) for r in rows}
    client = httpx.Client(
        timeout=90, follow_redirects=True, headers={"User-Agent": "public-tender-research/1.0"}
    )
    for q in QUERIES:
        if len(rows) >= target:
            break
        params = {
            "format": "json",
            "qterm": q,
            "rows": 80,
            "lang_exact": "English",
            "fl": "display_title,pdfurl",
        }
        docs = client.get(API, params=params).json().get("documents", {})
        for key, d in docs.items():
            title = re.sub(
                r"\s+", " ", d.get("display_title", "") if key != "facets" else ""
            ).strip()
            url = str(d.get("pdfurl", "")).replace("http://", "https://")
            if len(rows) >= target or not url or norm(title) in titles:
                continue
            if not WANTED.search(title) or UNWANTED.search(title):
                continue
            titles.add(norm(title))
            time.sleep(1.5)
            try:
                r = client.get(url)
            except httpx.HTTPError:
                continue
            if r.status_code != 200 or len(r.content) > 25_000_000 or not qualifies(r.content):
                continue
            path = (
                RAW / f"wb{len(rows) + 1:02d}_{norm(title).replace(' ', '_')[:30].strip('_')}.pdf"
            )
            path.write_bytes(r.content)
            values = [
                make_doc_id(path),
                path.name,
                title,
                "World Bank",
                url,
                NOTE,
                date.today().isoformat(),
            ]
            rows.append(dict(zip(FIELDS, values, strict=True)))
            with CSV.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print(len(rows), path.name, flush=True)
    print("total", len(rows))


if __name__ == "__main__":
    main()
