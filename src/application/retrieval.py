"""Caso de uso: recuperar los chunks más relevantes para una pregunta.

- vector: similitud coseno entre el embedding de la pregunta y el de cada chunk. Encuentra
  sinónimos ("plata para internet" ~ "estipendio para conectividad").
- lexical: BM25. Encuentra términos exactos que el embedding diluye: plataformas (ExpenseHub),
  canales de Slack (#people-avisos), montos.
- hybrid: combina los 2 rankings con Reciprocal Rank Fusion (src/domain/rules.py). El ranking
  léxico pesa LEXICAL_WEIGHT y el vectorial 1 (RRF ponderado).

Dos pasos opcionales (extra credits), apagados por defecto:
- multi-query: un QueryRewriter genera variantes de la pregunta; se busca con cada una y los
  rankings se fusionan con RRF. Ayuda con preguntas mal formuladas o telegráficas.
- re-ranking: un Reranker (cross-encoder) reordena los RERANK_CANDIDATES mejores leyendo la
  pregunta y cada chunk juntos, y se quedan los top_k.

Depende solo de los puertos Embedder, VectorSearch, LexicalSearch, QueryRewriter y Reranker: no
sabe que existen Chroma, OpenAI, rank-bm25 ni sentence-transformers.
"""

from dataclasses import replace

from src.domain.errors import IndexMismatchError
from src.domain.models import Chunk, ScoredChunk
from src.domain.ports import Embedder, LexicalSearch, QueryRewriter, Reranker, VectorSearch
from src.domain.rules import reciprocal_rank_fusion

MODES = ("hybrid", "vector", "lexical")
DEFAULT_TOP_K = 4
# Peso del ranking léxico en la fusión (el vectorial pesa 1). Elegido con los evals: ver README.
LEXICAL_WEIGHT = 0.5
# Candidatos que recibe el reranker: más que top_k, para que pueda subir un chunk que la fusión dejó abajo.
RERANK_CANDIDATES = 10


class HybridRetriever:
    def __init__(
        self,
        strategy: str,
        embedder: Embedder,
        vector: VectorSearch,
        lexical: LexicalSearch,
        chunks: list[Chunk],
        rewriter: QueryRewriter | None = None,
        reranker: Reranker | None = None,
    ):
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
        self.rewriter = rewriter
        self.reranker = reranker
        self.embedding_tokens = 0  # tokens de embeddings acumulados, para el costo
        self.rewrite_tokens = (0, 0)  # tokens de LLM del rewriter (entrada, salida), acumulados

    def vector_ranking(self, query: str) -> list[tuple[str, float]]:
        result = self.embedder.embed([query])
        self.embedding_tokens += result.tokens
        return self.vector.similar(result.vectors[0], limit=len(self.chunks))

    def search(self, query: str, mode: str = "hybrid", top_k: int = DEFAULT_TOP_K, lexical_weight: float = LEXICAL_WEIGHT) -> list[ScoredChunk]:
        if top_k < 1:
            raise ValueError(f"top_k debe ser al menos 1 (recibido: {top_k})")
        if mode not in MODES:
            raise ValueError(f"Modo desconocido: {mode}. Opciones: {', '.join(MODES)}")
        depth = max(top_k, RERANK_CANDIDATES) if self.reranker else top_k
        if self.rewriter:
            found = self._multi_query(query, mode, depth, lexical_weight)
        else:
            found = self._single(query, mode, depth, lexical_weight)
        if self.reranker:
            found = self.reranker.rerank(query, found)
        return found[:top_k]

    def _multi_query(self, query: str, mode: str, depth: int, lexical_weight: float) -> list[ScoredChunk]:
        """Busca con la pregunta y sus variantes, y fusiona los rankings con RRF (mismo peso cada uno)."""
        rewritten = self.rewriter.rewrite(query)
        tokens_in, tokens_out = self.rewrite_tokens
        self.rewrite_tokens = (tokens_in + rewritten.input_tokens, tokens_out + rewritten.output_tokens)
        results = [self._single(variant, mode, depth, lexical_weight) for variant in rewritten.queries]
        first_seen = {}
        for found in results:
            for item in found:
                first_seen.setdefault(item.chunk.chunk_id, item)
        fused = reciprocal_rank_fusion([[item.chunk.chunk_id for item in found] for found in results])
        ranked = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
        return [replace(first_seen[chunk_id], score=round(score, 4)) for chunk_id, score in ranked[:depth]]

    def _single(self, query: str, mode: str, top_k: int, lexical_weight: float) -> list[ScoredChunk]:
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
