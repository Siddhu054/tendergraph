"""Application settings. Everything comes from environment variables or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True, populate_by_name=True
    )

    # LLM
    llm_provider_model_extract: str = ""
    llm_provider_model_answer: str = ""
    llm_provider_model_judge: str = ""
    llm_api_key: str = ""
    llm_api_base: str = ""
    llm_timeout_s: float = 90
    llm_max_retries: int = 3

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    rerank_max_length: int = 512
    rerank_batch_size: int = 8

    # Stores
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "tender_chunks"
    graph_backend: Literal["arcadedb", "neo4j", "memory"] = "arcadedb"
    graph_url: str = "http://localhost:2480"
    graph_database: str = "tendergraph"
    graph_user: str = "root"
    graph_password: str = ""
    store_timeout_s: float = 30

    # Chunking
    chunk_strategy: Literal["structure", "fixed"] = "structure"
    chunk_max_tokens: int = 600
    chunk_overlap_tokens: int = 50
    chunk_prepend_heading: bool = True
    table_summaries: bool = True

    # Retrieval
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    rerank_candidates: int = 50
    final_top_k: int = 8

    # Graph expansion
    graph_seed_chunks: int = 10
    graph_expand_hops: int = 2
    graph_decay: float = 0.7
    graph_max_neighbors: int = 15
    graph_max_nodes: int = 60
    graph_edge_types: str = ""  # comma separated; empty = all weighted edge types
    # Share of the final ranking score taken from the path score (0 = pure reranker).
    graph_path_weight: float = 0.3

    # Pipeline
    context_token_budget: int = 6000
    max_retries: int = 1
    max_llm_calls_per_query: int = 6
    verify_groundedness: bool = True

    # API limits
    max_upload_mb: int = 50
    max_upload_pages: int = 600
    rate_limit_per_minute: int = 30
    query_timeout_s: float = 180
    cors_origins: str = "http://localhost:5173"
    clamav_host: str = ""
    clamav_port: int = 3310

    # Ingestion
    use_docling: bool = True
    use_ocr: bool = True
    page_quality_threshold: float = 0.5

    # Paths
    data_dir: Path = Path("data")
    eval_dir: Path = Path("eval")
    seed: int = 13

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def edge_type_list(self) -> list[str] | None:
        return [e.strip() for e in self.graph_edge_types.split(",") if e.strip()] or None

    @property
    def judge_model(self) -> str:
        return self.llm_provider_model_judge or self.llm_provider_model_answer


@lru_cache
def get_settings() -> Settings:
    return Settings()
