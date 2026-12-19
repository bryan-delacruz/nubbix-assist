"""Adaptador de búsqueda léxica con BM25 (rank-bm25). Implementa el puerto LexicalSearch.

El índice se arma en memoria con los textos guardados en el índice vectorial: no hace falta
re-indexar ni leer el corpus de nuevo. Con 27 chunks como máximo tarda milisegundos.
"""

import re
import unicodedata

from rank_bm25 import BM25Okapi

from src.domain.models import Chunk

# Palabras vacías frecuentes en las preguntas: no aportan para BM25 y aparecen en todos los chunks.
STOPWORDS = set("""
a al algo como con cual cuales cuando cuanto cuanta cuantos cuantas de del donde el ella en es esta este
hay la las le lo los me mi mis o para pero por puedo que se si sin sobre su sus te tengo tiene tu un una
uno y ya yo nubbix
""".split())
TOKEN = re.compile(r"#?[a-z0-9]+(?:[-.,@][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin acentos y sin palabras vacías. Conserva "#people-avisos", "25,000" y "it@nubbix.com"."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return [token for token in TOKEN.findall(text) if token not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.ids = [chunk.chunk_id for chunk in chunks]
        self.bm25 = BM25Okapi([tokenize(chunk.content) for chunk in chunks]) if chunks else None

    def rank(self, query: str) -> list[tuple[str, float]]:
        if not self.ids or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk_id, float(score)) for chunk_id, score in ranked if score > 0]
