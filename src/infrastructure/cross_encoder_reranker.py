"""Adaptador de re-ranking con un cross-encoder local (puerto Reranker). Extra credit.

Un cross-encoder lee la pregunta y el chunk juntos y devuelve un puntaje de relevancia. Es más
preciso que comparar embeddings por separado, pero más lento: por eso solo reordena los mejores
candidatos de la búsqueda híbrida, no todo el índice.

Modelo por defecto: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, entrenado con mMARCO (incluye
español). Corre en la CPU y se descarga de Hugging Face la primera vez (unos 470 MB). Necesita
las dependencias opcionales de requirements-rerank.txt.
"""

from dataclasses import replace

from src.domain.models import ScoredChunk

DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self._encoder = None  # se carga recién al primer uso: importar torch tarda varios segundos

    def _load(self):
        if self._encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(
                    "El re-ranking necesita dependencias opcionales: uv pip install -r requirements-rerank.txt"
                ) from error
            self._encoder = CrossEncoder(self.model)
        return self._encoder

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self._load().predict([(query, item.chunk.content) for item in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [replace(item, score=round(float(score), 4)) for item, score in ranked]
