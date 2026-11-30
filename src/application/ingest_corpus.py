"""Caso de uso: indexar el corpus con una estrategia de chunking (corpus -> chunks -> embeddings -> índice)."""

from dataclasses import dataclass

from src.domain.ports import ChunkingStrategy, Embedder, VectorIndexWriter


@dataclass(frozen=True)
class IngestReport:
    strategy: str
    chunks: int
    dimensions: int
    tokens: int


class IngestCorpus:
    def __init__(self, embedder: Embedder, index: VectorIndexWriter):
        self.embedder = embedder
        self.index = index

    def __call__(self, corpus: dict[str, str], strategy: ChunkingStrategy) -> IngestReport:
        chunks = [chunk for source, text in corpus.items() for chunk in strategy.split(source, text)]
        if not chunks:
            raise ValueError("El corpus no generó ningún chunk")
        result = self.embedder.embed([chunk.content for chunk in chunks])
        count = self.index.rebuild(chunks, result.vectors, self.embedder.model)
        return IngestReport(strategy=strategy.name, chunks=count, dimensions=len(result.vectors[0]), tokens=result.tokens)
