"""PDF/DOCX parsing: Docling first, PyMuPDF for weak pages, OCR as a last resort."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from tendergraph.chunking.numbering import parse_heading
from tendergraph.config import Settings
from tendergraph.ingestion.quality import garbled_ratio, page_confidence
from tendergraph.models import Block, PageQuality, ParsedDocument, ParsedPage

log = logging.getLogger(__name__)
_PAGE_WINDOW = 10  # pages per Docling call; keeps memory flat on long tenders


def parse_document(path: Path, doc_id: str, settings: Settings) -> ParsedDocument:
    """Parse a PDF or DOCX into page-anchored blocks."""
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _parse_docx(path, doc_id)
    if suffix != ".pdf":
        raise ValueError(f"Unsupported file type: {suffix}")
    return _parse_pdf(path, doc_id, settings)


# --- PDF ------------------------------------------------------------------------------------


def _parse_pdf(path: Path, doc_id: str, settings: Settings) -> ParsedDocument:
    import pymupdf

    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF is password protected")
        n_pages = pdf.page_count
        title = (pdf.metadata or {}).get("title") or ""
        native = [page.get_text("text") for page in pdf]

        docling: dict[int, list[Block]] = {}
        if settings.use_docling:
            # Pages with no text layer go straight to OCR; Docling would only add latency.
            docling = _docling_pages(path, [i + 1 for i, t in enumerate(native) if t.strip()])

        blocks: list[Block] = []
        pages: list[ParsedPage] = []
        quality: list[PageQuality] = []
        for pno in range(1, n_pages + 1):
            page_blocks, route, conf, text = _best_route(
                pdf[pno - 1], pno, native[pno - 1], docling.get(pno, []), settings
            )
            blocks.extend(page_blocks)
            pages.append(ParsedPage(page=pno, text=text))
            quality.append(
                PageQuality(
                    page=pno,
                    route=route,  # type: ignore[arg-type]
                    confidence=conf,
                    chars=len(text),
                    garbled_ratio=round(garbled_ratio(text), 4),
                )
            )
    blocks = drop_running_headers(blocks, n_pages)
    demote_heading_lists(blocks)
    assign_heading_paths(blocks)
    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        title=title or _guess_title(blocks, path),
        pages=pages,
        blocks=blocks,
        tables=[b for b in blocks if b.type == "table"],
        quality_report=quality,
    )


def _best_route(page: Any, pno: int, native: str, docling: list[Block], settings: Settings):
    """Pick the first route whose confidence clears the threshold, else the best one."""
    candidates: list[tuple[float, str, list[Block], str]] = []
    if docling:
        text = "\n".join(b.text for b in docling)
        tables = [b.text for b in docling if b.type == "table"]
        conf = page_confidence(text, tables)
        # Docling silently losing much of the native text layer is also a failure.
        kept = len(re.sub(r"\W", "", text)) / max(1, len(re.sub(r"\W", "", native)))
        conf = round(conf * min(1.0, kept / 0.8), 3)
        candidates.append((conf, "docling", docling, text))
        if conf >= settings.page_quality_threshold:
            return docling, "docling", conf, text
    mu_blocks = _pymupdf_blocks(page, pno)
    conf = page_confidence(native, [b.text for b in mu_blocks if b.type == "table"])
    candidates.append((conf, "pymupdf", mu_blocks, native))
    has_image = bool(page.get_images())
    # A short but clean page (a title page) needs no OCR unless it carries an image.
    if (
        conf < settings.page_quality_threshold
        and settings.use_ocr
        and (has_image or garbled_ratio(native) > 0.1)
    ):
        ocr_blocks = _ocr_blocks(page, pno)
        text = "\n".join(b.text for b in ocr_blocks)
        candidates.append((page_confidence(text), "ocr", ocr_blocks, text))
    best = max(candidates, key=lambda c: c[0])
    return best[2], best[1], best[0], best[3]


@lru_cache(maxsize=1)
def _docling_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # OCR is routed per page by this module
    opts.do_table_structure = True
    opts.generate_page_images = False
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _docling_pages(path: Path, pages: list[int]) -> dict[int, list[Block]]:
    """Run Docling in page windows. Returns {} for windows that fail, so callers fall back."""
    out: dict[int, list[Block]] = {}
    if not pages:
        return out
    try:
        converter = _docling_converter()
    except ImportError:
        log.warning("Docling is not installed; using PyMuPDF only")
        return out
    for start in range(pages[0], pages[-1] + 1, _PAGE_WINDOW):
        end = min(start + _PAGE_WINDOW - 1, pages[-1])
        try:
            result = converter.convert(path, page_range=(start, end))
            for block in _docling_blocks(result.document):
                out.setdefault(block.page, []).append(block)
        except Exception as exc:  # noqa: BLE001 - any parser failure must fall back
            log.warning("Docling failed on pages %s-%s: %s", start, end, exc)
    return out


def _docling_blocks(doc: Any) -> list[Block]:
    blocks: list[Block] = []
    for item, _level in doc.iterate_items():
        label = str(getattr(item, "label", "")).split(".")[-1].lower()
        if not getattr(item, "prov", None) or label in {"page_header", "page_footer", "picture"}:
            continue
        prov = item.prov[0]
        bbox = (prov.bbox.l, prov.bbox.t, prov.bbox.r, prov.bbox.b)
        if label == "table":
            text = item.export_to_markdown(doc=doc)
            kind = "table"
        else:
            text = getattr(item, "text", "") or ""
            # Docling moves list numbering ("14.2") into `marker`; put it back for clause ids.
            marker = (getattr(item, "marker", "") or "").strip()
            if marker and re.search(r"\w", marker) and not text.startswith(marker):
                text = f"{marker} {text}"
            kind = {"section_header": "heading", "title": "heading", "list_item": "list_item"}.get(
                label, "paragraph"
            )
        if text.strip():
            blocks.append(Block(type=kind, text=text.strip(), page=prov.page_no, bbox=bbox))  # type: ignore[arg-type]
    return blocks


def _pymupdf_blocks(page: Any, pno: int) -> list[Block]:
    """Blocks from the native text layer: split at numbered headings, with table detection."""
    import pymupdf

    items: list[tuple[float, Block]] = []
    table_rects = []
    try:
        for t in page.find_tables().tables:
            rows = t.extract()
            if len(rows) < 2 or len(rows[0]) < 2:
                continue
            rect = pymupdf.Rect(t.bbox)
            table_rects.append(rect)
            items.append(
                (
                    rect.y0,
                    Block(type="table", text=rows_to_markdown(rows), page=pno, bbox=tuple(rect)),
                )
            )
    except Exception as exc:  # noqa: BLE001
        log.debug("table detection failed on page %s: %s", pno, exc)
    for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks", sort=True):
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if btype != 0 or any(((rect.tl + rect.br) / 2) in r for r in table_rects):
            continue
        for i, piece in enumerate(split_lines_to_paragraphs(text)):
            items.append(
                (
                    y0 + i * 1e-3,
                    Block(type=classify_text(piece), text=piece, page=pno, bbox=tuple(rect)),  # type: ignore[arg-type]
                )  # type: ignore[arg-type]
            )
    return [b for _, b in sorted(items, key=lambda i: i[0])]


def rows_to_markdown(rows: list[list[str | None]]) -> str:
    clean = [[re.sub(r"\s+", " ", (c or "")).replace("|", "/").strip() for c in r] for r in rows]
    lines = ["| " + " | ".join(r) + " |" for r in clean]
    return "\n".join([lines[0], "|" + "---|" * len(clean[0]), *lines[1:]])


def split_lines_to_paragraphs(text: str) -> list[str]:
    """Join wrapped lines, starting a new paragraph at blank lines and numbered headings."""
    out: list[str] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            out.append(" ".join(cur))
            cur.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        # `cur` ending mid-sentence ("... in accordance with Clause") means a wrapped line.
        prev = cur[-1] if cur else ""
        wrapped = bool(
            re.search(r"(\b(clause|section|annex|article|and|or|to|of|in|with)|,)$", prev, re.I)
        )
        # A short previous heading line must not swallow the body that follows it.
        prev_head = parse_heading(prev) if len(cur) == 1 else None
        if not wrapped and (
            parse_heading(line) or (prev_head and not prev_head.body and len(prev) < 70)
        ):
            flush()
        cur.append(line)
    flush()
    return out


def classify_text(text: str) -> str:
    h = parse_heading(text)
    if h and not h.body and len(text) <= 120:
        return "heading"
    if len(text) <= 80 and text.isupper() and len(text.split()) >= 2:
        return "heading"
    return "paragraph"


# --- OCR ------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def _ocr_blocks(page: Any, pno: int) -> list[Block]:
    import numpy as np

    try:
        engine = _ocr_engine()
    except ImportError:
        log.warning("RapidOCR is not installed; page %s left as is", pno)
        return []
    pix = page.get_pixmap(dpi=200, alpha=False)
    img: Any = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[
        :, :, ::-1
    ]
    result = engine(img)
    texts = getattr(result, "txts", None)
    boxes = getattr(result, "boxes", None)
    if not texts or boxes is None:
        return []
    lines = sorted(
        (
            (min(p[1] for p in b), min(p[0] for p in b), max(p[1] for p in b), t)
            for b, t in zip(boxes, texts, strict=True)
        ),
        key=lambda r: (r[0], r[1]),
    )
    # Merge fragments that share a baseline, then break paragraphs on vertical gaps.
    rows: list[list[tuple[float, float, float, str]]] = []
    for ln in lines:
        if rows and abs(rows[-1][0][0] - ln[0]) < 0.5 * (ln[2] - ln[0]):
            rows[-1].append(ln)
        else:
            rows.append([ln])
    text = ""
    prev_bottom = None
    for row in rows:
        row.sort(key=lambda r: r[1])
        height = row[0][2] - row[0][0]
        if prev_bottom is not None and row[0][0] - prev_bottom > 0.9 * height:
            text += "\n"
        text += " ".join(r[3] for r in row) + "\n"
        prev_bottom = row[0][2]
    return [
        Block(type=classify_text(p), text=p, page=pno)  # type: ignore[arg-type]
        for p in split_lines_to_paragraphs(text)
    ]


# --- DOCX -----------------------------------------------------------------------------------


def _parse_docx(path: Path, doc_id: str) -> ParsedDocument:
    """DOCX has no fixed pages, so provenance uses explicit page breaks when present."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    page = 1
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            rows: list[list[str | None]] = [[c.text for c in r.cells] for r in item.rows]
            if rows:
                blocks.append(Block(type="table", text=rows_to_markdown(rows), page=page))
            continue
        assert isinstance(item, Paragraph)
        if item.contains_page_break or 'w:type="page"' in item._p.xml:
            page += 1
        text = item.text.strip()
        if text:
            style = (item.style.name if item.style else "") or ""
            kind = "heading" if style.startswith(("Heading", "Title")) else classify_text(text)
            blocks.append(Block(type=kind, text=text, page=page))  # type: ignore[arg-type]
    assign_heading_paths(blocks)
    texts = {p: "\n".join(b.text for b in blocks if b.page == p) for p in range(1, page + 1)}
    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        title=document.core_properties.title or _guess_title(blocks, path),
        pages=[ParsedPage(page=p, text=t) for p, t in texts.items()],
        blocks=blocks,
        tables=[b for b in blocks if b.type == "table"],
        quality_report=[
            PageQuality(
                page=p,
                route="docx",
                confidence=page_confidence(t),
                chars=len(t),
                garbled_ratio=garbled_ratio(t),
            )
            for p, t in texts.items()
        ],
    )


# --- shared post-processing -------------------------------------------------------------------


def drop_running_headers(blocks: list[Block], n_pages: int) -> list[Block]:
    """Remove short text repeated on most pages (headers, footers, page numbers)."""

    def key(b: Block) -> str:
        return re.sub(r"\d+", "#", b.text.strip().lower())

    seen: dict[str, set[int]] = {}
    for b in blocks:
        if len(b.text) <= 100:
            seen.setdefault(key(b), set()).add(b.page)
    limit = max(3, 0.5 * n_pages)
    # Bare clause numbers all normalise to "#.#", so running text must contain words.
    running = {k for k, p in seen.items() if len(p) >= limit and re.search(r"[a-z]{3}", k)}
    running_edge = _edge_headers(blocks, key)
    last_page: dict[str, int] = {}
    page_no = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)
    out = []
    for b in blocks:
        k = key(b)
        if k in running or page_no.match(b.text.strip()):
            continue
        if k in running_edge:
            # Section headers repeat the section title. Keep the first of each stretch of pages:
            # an isolated earlier use (table of contents) must not replace the real heading.
            previous = last_page.get(k)
            last_page[k] = b.page
            if not parse_heading(b.text) or (previous is not None and b.page - previous <= 2):
                continue
        out.append(b)
    return out


def _edge_headers(blocks: list[Block], key: Callable[[Block], str]) -> set[str]:
    """Short texts found at the top or bottom of at least four pages."""
    pages: dict[int, list[Block]] = {}
    for b in blocks:
        pages.setdefault(b.page, []).append(b)
    count: dict[str, int] = {}
    for items in pages.values():
        edge = {key(b) for b in [*items[:3], *items[-2:]] if len(b.text) <= 100}
        for k in edge:
            if re.search(r"[a-z]{3}", k):
                count[k] = count.get(k, 0) + 1
    return {k for k, n in count.items() if n >= 4}


def demote_heading_lists(blocks: list[Block]) -> None:
    """Turn runs of section headings with nothing between them into list items.

    Tables of contents and "the bidding document consists of ..." clauses list section titles;
    read as headings they would capture the text that follows.
    """
    run: list[Block] = []

    def close() -> None:
        if len(run) >= 3:
            for b in run:
                b.type = "list_item"
        run.clear()

    for b in blocks:
        # Bullets and page furniture between entries do not end a list.
        if b.type != "table" and not re.search(r"[A-Za-z]{3}", b.text):
            continue
        h = parse_heading(b.text) if b.type != "table" else None
        if h and h.kind != "clause":
            # A real heading usually starts a new page after the list.
            if run and run[-1].page != b.page:
                close()
            run.append(b)
        else:
            close()
    close()
    _demote_repeated(blocks)


def _demote_repeated(blocks: list[Block]) -> None:
    """When a section title occurs again later, the earlier use only announced it."""

    def words(title: str) -> str:
        return re.sub(r"[^a-z]", "", title.lower())[:10]

    later: dict[tuple[str, str], set[str]] = {}
    for b in reversed(blocks):
        h = parse_heading(b.text) if b.type not in ("table", "list_item") else None
        if not h or h.kind not in ("section", "part", "article", "chapter"):
            continue
        seen = later.setdefault((h.kind, h.number), set())
        title = words(h.title)
        if seen and (not title or title in seen or any(not t for t in seen)):
            b.type = "list_item"
        else:
            seen.add(title)


def is_unit_heading(block: Block) -> bool:
    """Named headings (Section, Annex, ...) count unless demoted to list items."""
    h = parse_heading(block.text) if block.type != "table" else None
    return bool(h) and not (block.type == "list_item" and h is not None and h.kind != "clause")


def assign_heading_paths(blocks: list[Block]) -> None:
    """Fill `heading_path` from numbering depth (unnumbered headings act as level 1)."""
    stack: list[tuple[int, str]] = []
    for b in blocks:
        if b.type != "table":
            h = parse_heading(b.text)
            if h and is_unit_heading(b) and (b.type == "heading" or h.title or h.body):
                label = b.text if not h.body else f"{h.number} {h.title}".strip()
                # Top-level integer clauses nest under sections but not under annexes' siblings.
                while stack and stack[-1][0] >= h.level:
                    stack.pop()
                stack.append((h.level, label[:120]))
            elif b.type == "heading":
                stack = [(1, b.text[:120])]
        b.heading_path = [t for _, t in stack]


def _guess_title(blocks: list[Block], path: Path) -> str:
    for b in blocks[:10]:
        if b.type == "heading" and not parse_heading(b.text):
            return b.text[:150]
    return path.stem.replace("_", " ")
