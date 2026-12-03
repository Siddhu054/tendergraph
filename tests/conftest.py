from pathlib import Path

import pytest

from tendergraph.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Offline settings: no Docling/OCR models, no servers."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        eval_dir=tmp_path / "eval",
        use_docling=False,
        use_ocr=False,
        table_summaries=False,
        graph_backend="memory",
        qdrant_url="local",
        llm_provider_model_extract="fake",
        llm_provider_model_answer="fake",
    )
