"""Pruebas de endurecimiento de seguridad y casos borde."""

from pathlib import Path

import pytest

from ingest.chunking import chunk_by_headings, document_title
from src.domain.rules import extract_json
from src.infrastructure.bm25_index import BM25Index
from src.infrastructure.config import Settings
from src.infrastructure.corpus_files import load_corpus


def test_settings_repr_hides_api_keys():
    settings = Settings(
        gemini_api_key="gem-secret-123",
        anthropic_api_key="ant-secret-456",
        openai_api_key="oai-secret-789",
        default_provider="openai",
        gemini_model="g",
        anthropic_model="a",
        openai_model="o",
        openai_reasoning_effort="none",
        embedding_model="e",
        rerank_model="r",
    )
    rendered = repr(settings)
    assert "gem-secret-123" not in rendered
    assert "ant-secret-456" not in rendered
    assert "oai-secret-789" not in rendered


def test_load_corpus_rejects_symlinks_outside_directory(tmp_path: Path):
    outside = tmp_path / "secret.md"
    outside.write_text("# Secret\n## Data\nprivate", encoding="utf-8")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "leak.md").symlink_to(outside)

    with pytest.raises(ValueError, match="fuera del directorio"):
        load_corpus(corpus_dir)


def test_extract_json_ignores_trailing_text_with_braces():
    raw = '{"answer": "14 días [hr.md_0]", "cited_chunks": ["hr.md_0"]}\nNota: {ignorar}'
    assert extract_json(raw) == '{"answer": "14 días [hr.md_0]", "cited_chunks": ["hr.md_0"]}'


def test_empty_document_and_empty_bm25_index_do_not_crash():
    assert document_title("") == ""
    assert chunk_by_headings("empty.md", "") == []
    assert BM25Index([]).rank("vacaciones") == []
