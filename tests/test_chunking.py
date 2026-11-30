"""Las 2 estrategias de chunking sobre el corpus real y sobre textos chicos de prueba."""

import pytest

from ingest.chunking import (
    REGISTRY,
    FixedSizeStrategy,
    build_chunks,
    chunk_by_fixed_size,
    chunk_by_headings,
    get_strategy,
    sections,
    word_boundary,
)
from src.infrastructure.corpus_files import load_corpus

DOC = "# Manual\n\n## Uno\nPrimera regla del manual.\n\n## Dos\nSegunda regla, un poco más larga que la primera."


def test_corpus_has_three_documents():
    assert set(load_corpus()) == {"finance_processes.md", "hr_policies.md", "it_manual.md"}


def test_headings_one_chunk_per_section():
    chunks = chunk_by_headings("doc.md", DOC)
    assert [c.section for c in chunks] == ["Uno", "Dos"]
    assert [c.chunk_id for c in chunks] == ["doc.md_0", "doc.md_1"]
    assert chunks[1].content.startswith("# Manual\n## Dos")  # cada chunk lleva el título del documento


def test_fixed_windows_overlap_and_keep_context():
    chunks = chunk_by_fixed_size("doc.md", DOC, size=40, overlap=15)
    assert len(chunks) > 2
    assert all(c.content.startswith("# Manual > ") for c in chunks)
    assert all(len(c.content.split("\n", 1)[1]) <= 40 for c in chunks)
    # el final de una ventana se repite al inicio de la siguiente
    first_body, second_body = (c.content.split("\n", 1)[1] for c in chunks[:2])
    assert first_body.split()[-1] in second_body


def test_fixed_never_cuts_words():
    words = set(DOC.split())
    for chunk in chunk_by_fixed_size("doc.md", DOC, size=30, overlap=10):
        assert set(chunk.content.split("\n", 1)[1].split()) <= words


@pytest.mark.parametrize("size, overlap", [(100, 100), (100, 150), (100, -1)])
def test_fixed_rejects_bad_overlap(size, overlap):
    with pytest.raises(ValueError):
        chunk_by_fixed_size("doc.md", DOC, size=size, overlap=overlap)


def test_long_word_is_cut_anyway():
    chunks = chunk_by_fixed_size("doc.md", "# T\n" + "x" * 50, size=20, overlap=5)
    assert len(chunks) >= 3


def test_real_corpus_counts():
    assert len(build_chunks("headings")) == 18
    assert len(build_chunks("fixed")) >= 20  # la consigna pide al menos 20 en alguna estrategia


def test_unknown_strategy():
    with pytest.raises(ValueError, match="Estrategia desconocida"):
        build_chunks("semantic")


def test_empty_corpus_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


def test_sections_and_word_boundary():
    assert [title for title, _, _ in sections(DOC)] == ["Uno", "Dos"]
    assert word_boundary("hola mundo", 7) == 4
    assert word_boundary("hola", 10) == 4


def test_long_url_does_not_creep_char_by_char():
    text = "# T\n## S\n" + "palabra " * 10 + "https://" + "x" * 380 + " fin " + "palabra " * 10
    chunks = chunk_by_fixed_size("doc.md", text, size=400, overlap=100)
    assert len(chunks) <= 6
    assert "fin" in " ".join(c.content for c in chunks)  # no se pierde texto


def test_strategies_are_registered_by_name():
    assert set(REGISTRY) == {"headings", "fixed"}
    assert get_strategy("fixed").split("doc.md", DOC)[0].strategy == "fixed"


def test_fixed_strategy_parameters():
    small = FixedSizeStrategy(size=40, overlap=10)
    assert len(small.split("doc.md", DOC)) > len(get_strategy("fixed").split("doc.md", DOC))
