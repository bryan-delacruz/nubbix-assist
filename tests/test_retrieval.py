"""Índice, búsqueda vectorial, léxica e híbrida, con embeddings falsos y Chroma en tmp_path."""

import pytest

from src import vector_store
from src.retriever import Retriever, reciprocal_rank_fusion, tokenize


def test_tokenize_keeps_exact_terms():
    tokens = tokenize("¿En qué canal aviso? #people-avisos, $25,000 ARS e it@nubbix.com")
    assert "#people-avisos" in tokens
    assert "it@nubbix.com" in tokens
    assert "25,000" in tokens
    assert "canal" in tokens and "aviso" in tokens
    assert "que" not in tokens and "en" not in tokens  # palabras vacías


def test_rrf_rewards_chunks_in_both_rankings():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])
    assert max(scores, key=scores.get) == "b"
    assert scores["a"] == pytest.approx(1 / 61)


def test_rrf_weights():
    scores = reciprocal_rank_fusion([["a"], ["b"]], [1.0, 0.5])
    assert scores["a"] == pytest.approx(2 * scores["b"])


def test_index_has_metadata(index):
    collection = vector_store.open_collection("fixed")
    assert collection.count() >= 20
    assert collection.metadata["hnsw:space"] == "cosine"
    chunk = vector_store.all_chunks(collection)[0]
    assert chunk.strategy == "fixed" and chunk.source.endswith(".md")


def test_rebuild_replaces_collection(index, embedder):
    from ingest.chunking import build_chunks

    chunks = build_chunks("headings")[:3]
    assert vector_store.rebuild_collection(chunks, embedder.embed([c.content for c in chunks]).vectors, embedder.model) == 3


def test_rebuild_without_chunks():
    with pytest.raises(ValueError):
        vector_store.rebuild_collection([], [], "m")


def test_missing_index_is_clear_error(tmp_path, monkeypatch, embedder):
    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "vacío")
    with pytest.raises(RuntimeError, match="python -m ingest.ingest"):
        Retriever("headings", embedder)


def test_embedding_model_mismatch(index, embedder):
    embedder.model = "otro-modelo"
    with pytest.raises(RuntimeError, match="se creó con fake-embedding"):
        Retriever("headings", embedder)


@pytest.mark.parametrize("mode", ["vector", "lexical", "hybrid"])
def test_each_mode_finds_the_slack_channel(retriever, mode):
    results = retriever.search("aviso por #people-avisos si falto por enfermedad", mode=mode, top_k=3)
    # Los embeddings falsos son una bolsa de palabras: alcanza con que el chunk esté en el top 3.
    assert "Licencias por Enfermedad y Ausentismo" in [item.chunk.section for item in results]
    assert len(results) <= 3


def test_hybrid_reports_ranks_from_both_lists(retriever):
    top = retriever.search("ExpenseHub rendiciones", mode="hybrid", top_k=2)[0]
    assert top.vector_rank is not None and top.lexical_rank is not None


def test_lexical_skips_chunks_without_matching_words(retriever):
    assert retriever.search("xyzzy", mode="lexical") == []


def test_embedding_tokens_are_counted(retriever):
    retriever.search("vacaciones", mode="vector")
    assert retriever.embedding_tokens > 0


def test_unknown_mode(retriever):
    with pytest.raises(ValueError, match="Modo desconocido"):
        retriever.search("hola", mode="semantic")


@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_must_be_positive(retriever, top_k):
    with pytest.raises(ValueError, match="top_k"):
        retriever.search("vacaciones", top_k=top_k)


def test_other_chroma_errors_are_not_hidden(index, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("disco bloqueado")

    monkeypatch.setattr(vector_store.chromadb, "PersistentClient", broken)
    with pytest.raises(OSError, match="disco bloqueado"):
        vector_store.open_collection("headings")
