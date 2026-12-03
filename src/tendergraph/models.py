"""Domain models shared between packages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

BlockType = Literal["heading", "paragraph", "list_item", "table"]
ChunkType = Literal["clause", "table", "annex", "definition"]


class Block(BaseModel):
    """One parsed layout element with page provenance."""

    type: BlockType
    text: str
    page: int
    bbox: tuple[float, float, float, float] | None = None
    heading_path: list[str] = Field(default_factory=list)
    suspicious: bool = False


class PageQuality(BaseModel):
    page: int
    route: Literal["docling", "pymupdf", "ocr", "docx"]
    confidence: float
    chars: int
    garbled_ratio: float


class SafetyFinding(BaseModel):
    page: int
    kind: str
    excerpt: str


class ParsedPage(BaseModel):
    page: int
    text: str


class ParsedDocument(BaseModel):
    doc_id: str
    filename: str
    title: str = ""
    issuer: str = ""
    source_url: str = ""
    pages: list[ParsedPage]
    blocks: list[Block]
    tables: list[Block] = Field(default_factory=list)
    quality_report: list[PageQuality] = Field(default_factory=list)
    safety_report: list[SafetyFinding] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    clause_id: str
    clause_number: str = ""
    clause_title: str = ""
    heading_path: list[str] = Field(default_factory=list)
    page_start: int
    page_end: int
    chunk_type: ChunkType = "clause"
    text: str
    summary: str = ""
    order: int = 0
    suspicious: bool = False
    covers: list[str] = Field(default_factory=list)  # clauses overlapped (fixed chunking only)

    @property
    def clause_ids(self) -> list[str]:
        return self.covers or [self.clause_id]

    def embed_text(self, with_heading: bool = True) -> str:
        """Text used for embedding and reranking: heading path, summary, then body."""
        head = " > ".join(self.heading_path) if with_heading else ""
        return "\n".join(p for p in (head, self.summary, self.text) if p)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class PathStep(BaseModel):
    """One traversed edge, in the direction the expansion walked it."""

    source: str
    edge: str
    target: str
    reverse: bool = False


class Evidence(BaseModel):
    chunk_id: str
    text: str
    doc_id: str
    clause_id: str
    page: int
    score: float
    source: Literal["vector", "bm25", "hybrid", "graph"]
    hop_distance: int = 0
    path: list[PathStep] = Field(default_factory=list)
    heading_path: list[str] = Field(default_factory=list)
    page_end: int = 0
    order: int = 0
    chunk_type: str = "clause"
    suspicious: bool = False
    covers: list[str] = Field(default_factory=list)

    @property
    def clause_ids(self) -> list[str]:
        return self.covers or [self.clause_id]


class Node(BaseModel):
    id: str
    type: str
    props: dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    source: str
    target: str
    type: str
    props: dict[str, Any] = Field(default_factory=dict)


class SubGraph(BaseModel):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
