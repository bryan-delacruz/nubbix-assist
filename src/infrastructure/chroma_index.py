"""Adaptador de Chroma: índice vectorial persistido en data/chroma/, una colección por estrategia.

Implementa los puertos VectorSearch (consulta) y VectorIndexWriter (ingesta).
"""

from pathlib import Path

import chromadb

from src.domain.errors import IndexNotFoundError
from src.domain.models import Chunk

CHROMA_DIR = Path(__file__).resolve().parents[2] / "data" / "chroma"
DISTANCE = "cosine"  # Chroma devuelve distancia = 1 - similitud coseno


def collection_name(strategy: str) -> str:
    return f"nubbix_{strategy}"


class ChromaIndex:
    def __init__(self, strategy: str, path: Path | None = None):
        self.strategy = strategy
        self.name = collection_name(strategy)
        self.db = chromadb.PersistentClient(path=str(path or CHROMA_DIR))
        self._collection = None

    # --- VectorIndexWriter ---

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]], embedding_model: str) -> int:
        """Borra la colección de la estrategia y la vuelve a crear con estos chunks."""
        if not chunks:
            raise ValueError("No hay chunks para indexar")
        if self._exists():
            self.db.delete_collection(self.name)
        collection = self.db.create_collection(
            name=self.name,
            embedding_function=None,  # los embeddings se calculan afuera, con el Embedder
            metadata={"hnsw:space": DISTANCE, "embedding_model": embedding_model, "strategy": self.strategy},
        )
        collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.content for chunk in chunks],
            metadatas=[{"source": chunk.source, "section": chunk.section, "strategy": chunk.strategy} for chunk in chunks],
        )
        self._collection = collection
        return collection.count()

    # --- VectorSearch ---

    @property
    def embedding_model(self) -> str | None:
        return (self.collection.metadata or {}).get("embedding_model")

    def similar(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        found = self.collection.query(query_embeddings=[vector], n_results=limit)
        # Distancia coseno (1 - similitud): se convierte a similitud, mayor es mejor.
        return [(chunk_id, 1 - distance) for chunk_id, distance in zip(found["ids"][0], found["distances"][0])]

    def chunks(self) -> list[Chunk]:
        data = self.collection.get(include=["documents", "metadatas"])
        return [
            Chunk(chunk_id=chunk_id, source=meta["source"], section=meta["section"], strategy=meta["strategy"], content=text)
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    @property
    def collection(self):
        """La colección ya indexada. Solo un índice inexistente se informa como 'corre la ingesta'."""
        if self._collection is None:
            if not self._exists():
                raise IndexNotFoundError(
                    f"No existe el índice de la estrategia '{self.strategy}'. "
                    f"Corre primero: python -m ingest.ingest --strategy {self.strategy}"
                )
            self._collection = self.db.get_collection(self.name, embedding_function=None)
        return self._collection

    def _exists(self) -> bool:
        return self.name in [collection.name for collection in self.db.list_collections()]
