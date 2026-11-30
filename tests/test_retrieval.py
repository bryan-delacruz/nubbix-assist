"""Adaptadores de índice (Chroma, BM25), reglas de fusión y el retriever híbrido."""

import pytest

from ingest.chunking import build_chunks
from src.application.retrieval import HybridRetriever
from src.domain.errors import IndexMismatchError, IndexNotFoundError
from src.domain.rules import reciprocal_rank_fusion
from src.infrastructure import chroma_index
from src.infrastructure.bm25_index import BM25Index, tokenize
from src.infrastructure.chroma_index import ChromaIndex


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
    collection = ChromaIndex("fixed", index).collection
    assert collection.count() >= 20
    assert collection.metadata["hnsw:space"] == "cosine"
    chunk = ChromaIndex("fixed", index).chunks()[0]
    assert chunk.strategy == "fixed" and chunk.source.endswith(".md")


def test_rebuild_replaces_collection(index, embedder):
    chunks = build_chunks("headings")[:3]
    assert ChromaIndex("headings", index).rebuild(chunks, embedder.embed([c.content for c in chunks]).vectors, embedder.model) == 3


def test_rebuild_without_chunks(tmp_path):
    with pytest.raises(ValueError):
        ChromaIndex("headings", tmp_path).rebuild([], [], "m")


def test_missing_index_is_clear_error(tmp_path):
    with pytest.raises(IndexNotFoundError, match="python -m ingest.ingest"):
        ChromaIndex("headings", tmp_path / "vacío").chunks()


def test_other_chroma_errors_are_not_hidden(monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise OSError("disco bloqueado")

    monkeypatch.setattr(chroma_index.chromadb, "PersistentClient", broken)
    with pytest.raises(OSError, match="disco bloqueado"):
        ChromaIndex("headings", tmp_path)


def test_embedding_model_mismatch(container, embedder):
    embedder.model = "otro-modelo"
    with pytest.raises(IndexMismatchError, match="se creó con fake-embedding"):
        container.retriever("headings")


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


def test_retriever_works_with_any_adapter(embedder):
    """El retriever solo conoce los puertos: funciona con un índice en memoria, sin Chroma."""
    chunks = build_chunks("headings")

    class MemoryIndex:
        embedding_model = embedder.model

        def similar(self, vector, limit):
            scored = [(c.chunk_id, sum(a * b for a, b in zip(vector, embedder.vector(c.content)))) for c in chunks]
            return sorted(scored, key=lambda pair: pair[1], reverse=True)[:limit]

    retriever = HybridRetriever("headings", embedder, MemoryIndex(), BM25Index(chunks), chunks)
    assert retriever.search("ExpenseHub", mode="hybrid", top_k=2)
