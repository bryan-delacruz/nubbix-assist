"""Caso de uso: recuperar los chunks más relevantes para una pregunta.

- vector: similitud coseno entre el embedding de la pregunta y el de cada chunk. Encuentra
  sinónimos ("plata para internet" ~ "estipendio para conectividad").
- lexical: BM25. Encuentra términos exactos que el embedding diluye: plataformas (ExpenseHub),
  canales de Slack (#people-avisos), montos.
- hybrid: combina los 2 rankings con Reciprocal Rank Fusion (src/domain/rules.py). El ranking
  léxico pesa LEXICAL_WEIGHT y el vectorial 1 (RRF ponderado).

Depende solo de los puertos Embedder, VectorSearch y LexicalSearch: no sabe que existen Chroma,
OpenAI ni rank-bm25.
"""

from src.domain.errors import IndexMismatchError
from src.domain.models import Chunk, ScoredChunk
from src.domain.ports import Embedder, LexicalSearch, VectorSearch
from src.domain.rules import reciprocal_rank_fusion

MODES = ("hybrid", "vector", "lexical")
DEFAULT_TOP_K = 4
# Peso del ranking léxico en la fusión (el vectorial pesa 1). Elegido con los evals: ver README.
LEXICAL_WEIGHT = 0.5


class HybridRetriever:
    def __init__(self, strategy: str, embedder: Embedder, vector: VectorSearch, lexical: LexicalSearch, chunks: list[Chunk]):
        if vector.embedding_model and vector.embedding_model != embedder.model:
            raise IndexMismatchError(
                f"El índice '{strategy}' se creó con {vector.embedding_model} y la consulta usa {embedder.model}. "
                f"Vuelve a correr: python -m ingest.ingest --strategy {strategy}"
            )
        self.strategy = strategy
        self.embedder = embedder
        self.vector = vector
        self.lexical = lexical
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.embedding_tokens = 0  # tokens de embeddings acumulados, para el costo

    def vector_ranking(self, query: str) -> list[tuple[str, float]]:
        result = self.embedder.embed([query])
        self.embedding_tokens += result.tokens
        return self.vector.similar(result.vectors[0], limit=len(self.chunks))

    def search(self, query: str, mode: str = "hybrid", top_k: int = DEFAULT_TOP_K, lexical_weight: float = LEXICAL_WEIGHT) -> list[ScoredChunk]:
        if top_k < 1:
            raise ValueError(f"top_k debe ser al menos 1 (recibido: {top_k})")
        if mode not in MODES:
            raise ValueError(f"Modo desconocido: {mode}. Opciones: {', '.join(MODES)}")
        vector = self.vector_ranking(query) if mode in ("hybrid", "vector") else []
        lexical = self.lexical.rank(query) if mode in ("hybrid", "lexical") else []
        vector_rank = {chunk_id: n for n, (chunk_id, _) in enumerate(vector, start=1)}
        lexical_rank = {chunk_id: n for n, (chunk_id, _) in enumerate(lexical, start=1)}

        if mode == "vector":
            ranked = vector
        elif mode == "lexical":
            ranked = lexical
        else:
            fused = reciprocal_rank_fusion(
                [[chunk_id for chunk_id, _ in vector], [chunk_id for chunk_id, _ in lexical]], [1.0, lexical_weight]
            )
            ranked = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)

        return [
            ScoredChunk(self.chunks[chunk_id], round(score, 4), vector_rank.get(chunk_id), lexical_rank.get(chunk_id))
            for chunk_id, score in ranked[:top_k]
        ]
