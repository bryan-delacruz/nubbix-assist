"""Adaptador de re-ranking con un cross-encoder local (puerto Reranker). Extra credit.

Un cross-encoder lee la pregunta y el chunk juntos y devuelve un puntaje de relevancia. Es más
preciso que comparar embeddings por separado, pero más lento: por eso solo reordena los mejores
candidatos de la búsqueda híbrida, no todo el índice.

Modelo por defecto: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, entrenado con mMARCO (incluye
español). Corre en la CPU y se descarga de Hugging Face la primera vez (unos 470 MB). Necesita
las dependencias opcionales de requirements-rerank.txt.
"""

import importlib.util
from dataclasses import replace

from src.domain.models import ScoredChunk

DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MISSING_DEPS = "El re-ranking necesita dependencias opcionales: uv pip install -r requirements-rerank.txt"


def deps_installed() -> bool:
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except ValueError:  # el módulo ya está cargado sin __spec__: está disponible
        return True


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_MODEL):
        # Se verifica al armar el reranker, así la CLI lo informa como error de configuración y no
        # como un traceback en medio de la consulta.
        if not deps_installed():
            raise RuntimeError(MISSING_DEPS)
        self.model = model
        self._encoder = None  # se carga recién al primer uso: importar torch tarda varios segundos

    def _load(self):
        if self._encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(MISSING_DEPS) from error
            self._encoder = CrossEncoder(self.model)
        return self._encoder

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self._load().predict([(query, item.chunk.content) for item in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [replace(item, score=round(float(score), 4)) for item, score in ranked]
