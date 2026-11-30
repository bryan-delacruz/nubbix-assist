"""Índice vectorial en Chroma, persistido en data/chroma/. Una colección por estrategia de chunking."""

from pathlib import Path

import chromadb

from ingest.chunking import Chunk

CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
DISTANCE = "cosine"  # Chroma devuelve distancia = 1 - similitud coseno


def collection_name(strategy: str) -> str:
    return f"nubbix_{strategy}"


def client(path: Path | None = None):
    """Cliente de Chroma sobre la carpeta del índice (CHROMA_DIR si no se indica otra)."""
    return chromadb.PersistentClient(path=str(path or CHROMA_DIR))


def rebuild_collection(chunks: list[Chunk], vectors: list[list[float]], embedding_model: str, path: Path | None = None) -> int:
    """Borra la colección de la estrategia y la vuelve a crear con estos chunks. Devuelve cuántos indexó."""
    if not chunks:
        raise ValueError("No hay chunks para indexar")
    strategy = chunks[0].strategy
    db = client(path)
    name = collection_name(strategy)
    if name in [collection.name for collection in db.list_collections()]:
        db.delete_collection(name)
    collection = db.create_collection(
        name=name,
        embedding_function=None,  # los embeddings se calculan afuera, con el modelo de OpenAI
        metadata={"hnsw:space": DISTANCE, "embedding_model": embedding_model, "strategy": strategy},
    )
    collection.add(
        ids=[chunk.chunk_id for chunk in chunks],
        embeddings=vectors,
        documents=[chunk.content for chunk in chunks],
        metadatas=[{"source": chunk.source, "section": chunk.section, "strategy": chunk.strategy} for chunk in chunks],
    )
    return collection.count()


def open_collection(strategy: str, path: Path | None = None):
    """Abre la colección ya indexada. Falla con un mensaje claro si falta correr la ingesta."""
    db = client(path)
    name = collection_name(strategy)
    if name not in [collection.name for collection in db.list_collections()]:
        raise RuntimeError(
            f"No existe el índice de la estrategia '{strategy}'. Corre primero: python -m ingest.ingest --strategy {strategy}"
        )
    return db.get_collection(name, embedding_function=None)  # otros errores de Chroma se muestran tal cual


def all_chunks(collection) -> list[Chunk]:
    """Todos los chunks de la colección, para la búsqueda léxica (BM25)."""
    data = collection.get(include=["documents", "metadatas"])
    return [
        Chunk(chunk_id=chunk_id, source=meta["source"], section=meta["section"], strategy=meta["strategy"], content=text)
        for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]
