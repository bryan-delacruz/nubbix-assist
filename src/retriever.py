"""Búsqueda vectorial, léxica (BM25) e híbrida (Reciprocal Rank Fusion).

- vector: similitud coseno entre el embedding de la pregunta y el de cada chunk (Chroma).
  Encuentra sinónimos ("plata para internet" ~ "estipendio para conectividad").
- lexical: BM25 sobre las palabras de cada chunk. Encuentra términos exactos que el embedding
  diluye: nombres de plataformas (ExpenseHub), canales de Slack (#people-avisos), montos.
- hybrid: combina los 2 rankings con Reciprocal Rank Fusion (RRF):
      score(chunk) = Σ 1 / (RRF_K + posición del chunk en cada ranking)
  RRF solo usa posiciones, no los puntajes: el coseno (0 a 1) y BM25 (sin tope) no son
  comparables, así que sumarlos con pesos exigiría normalizarlos y calibrar los pesos.
  RRF_K = 60 es el valor del paper original (Cormack et al., 2009): suaviza la diferencia
  entre el puesto 1 y el 2 para que un solo ranking no domine. LEXICAL_WEIGHT permite que el
  ranking léxico pese menos que el vectorial (RRF ponderado).

El índice BM25 se arma en memoria al abrir el retriever, con los textos guardados en Chroma:
no hace falta re-indexar ni leer el corpus de nuevo.
"""

import re
import unicodedata
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from ingest.chunking import Chunk
from src.embeddings import Embedder
from src.vector_store import all_chunks, open_collection

MODES = ("hybrid", "vector", "lexical")
RRF_K = 60
DEFAULT_TOP_K = 4
# Peso del ranking léxico en la fusión (el vectorial pesa 1). Elegido con los evals: ver README.
LEXICAL_WEIGHT = 0.5

# Palabras vacías frecuentes en las preguntas: no aportan para BM25 y aparecen en todos los chunks.
STOPWORDS = set("""
a al algo como con cual cuales cuando cuanto cuanta cuantos cuantas de del donde el ella en es esta este
hay la las le lo los me mi mis o para pero por puedo que se si sin sobre su sus te tengo tiene tu un una
uno y ya yo nubbix
""".split())
TOKEN = re.compile(r"#?[a-z0-9]+(?:[-.,@][a-z0-9]+)*")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # el puntaje del modo usado: coseno, BM25 o RRF
    vector_rank: int | None = None  # posición (desde 1) en el ranking vectorial, si se calculó
    lexical_rank: int | None = None  # posición (desde 1) en el ranking léxico, si se calculó


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin acentos y sin palabras vacías. Conserva "#people-avisos", "25,000" y "it@nubbix.com"."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return [token for token in TOKEN.findall(text) if token not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], weights: list[float] | None = None, k: int = RRF_K) -> dict[str, float]:
    """Combina rankings de IDs (el mejor primero) en un puntaje RRF por ID: Σ peso / (k + posición)."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + position)
    return scores


class Retriever:
    def __init__(self, strategy: str, embedder: Embedder):
        self.strategy = strategy
        self.embedder = embedder
        self.collection = open_collection(strategy)
        indexed_with = (self.collection.metadata or {}).get("embedding_model")
        if indexed_with and indexed_with != embedder.model:
            raise RuntimeError(
                f"El índice '{strategy}' se creó con {indexed_with} y la consulta usa {embedder.model}. "
                f"Vuelve a correr: python -m ingest.ingest --strategy {strategy}"
            )
        self.chunks = {chunk.chunk_id: chunk for chunk in all_chunks(self.collection)}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[chunk_id].content) for chunk_id in self.ids])
        self.embedding_tokens = 0  # tokens de embeddings acumulados, para el costo

    def vector_ranking(self, query: str) -> list[tuple[str, float]]:
        result = self.embedder.embed([query])
        self.embedding_tokens += result.tokens
        found = self.collection.query(query_embeddings=result.vectors, n_results=len(self.ids))
        # Chroma devuelve distancia coseno (1 - similitud): se convierte a similitud.
        return [(chunk_id, 1 - distance) for chunk_id, distance in zip(found["ids"][0], found["distances"][0])]

    def lexical_ranking(self, query: str) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk_id, float(score)) for chunk_id, score in ranked if score > 0]

    def search(self, query: str, mode: str = "hybrid", top_k: int = DEFAULT_TOP_K, lexical_weight: float = LEXICAL_WEIGHT) -> list[ScoredChunk]:
        if top_k < 1:
            raise ValueError(f"top_k debe ser al menos 1 (recibido: {top_k})")
        if mode not in MODES:
            raise ValueError(f"Modo desconocido: {mode}. Opciones: {', '.join(MODES)}")
        vector = self.vector_ranking(query) if mode in ("hybrid", "vector") else []
        lexical = self.lexical_ranking(query) if mode in ("hybrid", "lexical") else []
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
