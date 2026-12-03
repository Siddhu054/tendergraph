"""Upload, status and parse reports."""

from __future__ import annotations

import io
import logging
import re
import zipfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from tendergraph.api.db import ACTIVE
from tendergraph.api.deps import ApiState, clamav_scan, get_state, rate_limit
from tendergraph.ingestion.pipeline import SUPPORTED, ingest_file, make_doc_id
from tendergraph.models import ParsedDocument

log = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])
State = Annotated[ApiState, Depends(get_state)]


def safe_name(name: str) -> str:
    base = re.split(r"[\\/]", name)[-1]
    stem, dot, ext = base.rpartition(".")
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")[:80] or "document"
    return f"{stem}{dot}{ext.lower()}"


def validate_upload(name: str, data: bytes, st: ApiState) -> None:
    """Check type by content, size of the document, and malware when ClamAV is configured."""
    s = st.settings
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(415, f"Only {', '.join(sorted(SUPPORTED))} files are accepted.")
    if suffix == ".pdf":
        import pymupdf

        if b"%PDF-" not in data[:1024]:
            raise HTTPException(415, "The file is not a PDF.")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise HTTPException(422, "The PDF is password protected.")
                pages = pdf.page_count
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, "The PDF could not be opened.") from exc
        if pages > s.max_upload_pages:
            raise HTTPException(413, f"The PDF has more than {s.max_upload_pages} pages.")
    else:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if "word/document.xml" not in z.namelist():
                    raise HTTPException(415, "The file is not a Word document.")
                if sum(i.file_size for i in z.infolist()) > 20 * s.max_upload_mb * 1024 * 1024:
                    raise HTTPException(413, "The document expands to too much data.")
        except zipfile.BadZipFile as exc:
            raise HTTPException(415, "The file is not a Word document.") from exc
    if s.clamav_host:
        try:
            hit = clamav_scan(data, s.clamav_host, s.clamav_port)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(503, "Malware scanner unavailable.") from exc
        if hit:
            raise HTTPException(422, "The file was rejected by the malware scanner.")


def run_ingestion(st: ApiState, path: Path, doc_id: str) -> None:
    try:
        st.db.upsert(doc_id, status="parsing", error="")
        doc = ingest_file(path, st.settings, doc_id)
        st.db.upsert(
            doc_id, status="indexing", pages=len(doc.pages), flagged=len(doc.safety_report)
        )
        chunks = st.app.index_document(doc)
        st.db.upsert(doc_id, status="building_graph", chunks=len(chunks))
        if st.app.graph_or_none() is None:
            st.db.upsert(doc_id, status="ready", error="Graph store unavailable; graph not built.")
            return
        r = st.app.build_graph(doc, chunks)
        st.db.upsert(
            doc_id,
            status="ready",
            refs_found=r.references_found,
            refs_resolved=r.references_resolved,
            error=f"{r.extraction_failed} clauses could not be extracted."
            if r.extraction_failed
            else "",
        )
    except Exception as exc:  # noqa: BLE001 - job failures are reported through status
        log.exception("ingestion of %s failed", doc_id)
        st.db.upsert(doc_id, status="failed", error=f"{type(exc).__name__} while processing")


@router.post("", status_code=202, dependencies=[Depends(rate_limit)])
async def upload(files: list[UploadFile], st: State) -> list[dict]:
    limit = st.settings.max_upload_mb * 1024 * 1024
    accepted: list[tuple[str, bytes]] = []
    for f in files:
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"Files may be at most {st.settings.max_upload_mb} MB.")
        name = safe_name(f.filename or "document")
        validate_upload(name, data, st)
        accepted.append((name, data))
    out = []
    st.settings.raw_dir.mkdir(parents=True, exist_ok=True)
    for name, data in accepted:
        path = st.settings.raw_dir / name
        if path.exists() and path.read_bytes() != data:
            n = 2
            while (alt := path.with_stem(f"{path.stem}_{n}")).exists():
                n += 1
            path = alt
        path.write_bytes(data)
        doc_id = make_doc_id(path)
        current = st.db.get(doc_id)
        if not current or current["status"] not in (*ACTIVE, "ready"):
            st.db.upsert(doc_id, filename=path.name, status="queued", error="")
            st.jobs.submit(run_ingestion, st, path, doc_id)
        out.append(st.db.get(doc_id))
    return [d for d in out if d]


@router.get("")
def list_documents(st: State) -> list[dict]:
    known = {d["doc_id"]: d for d in st.db.all()}
    # Documents ingested through the CLI have no job row.
    for p in sorted(st.settings.processed_dir.glob("*.json")):
        if p.stem not in known:
            doc = ParsedDocument.model_validate_json(p.read_text(encoding="utf-8"))
            st.db.upsert(
                p.stem, filename=doc.filename, status="ready",
                pages=len(doc.pages), flagged=len(doc.safety_report),
            )  # fmt: skip
            known[p.stem] = st.db.get(p.stem) or {}
    return list(known.values())


@router.get("/{doc_id}/report")
def report(doc_id: str, st: State) -> dict:
    if not re.fullmatch(r"[a-z0-9_]{1,80}", doc_id):
        raise HTTPException(404, "Document not found.")
    path = st.settings.processed_dir / f"{doc_id}.json"
    if not path.exists():
        raise HTTPException(404, "Document not found.")
    doc = ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "pages": len(doc.pages),
        "tables": len(doc.tables),
        "quality": [q.model_dump() for q in doc.quality_report],
        "safety": [f.model_dump() for f in doc.safety_report],
        "job": st.db.get(doc_id),
    }
