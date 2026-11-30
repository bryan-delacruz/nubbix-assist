"""Puertos: las interfaces que la aplicación necesita del mundo exterior.

La capa de aplicación depende solo de estas abstracciones (principio de inversión de
dependencias). Los adaptadores de src/infrastructure/ las implementan con OpenAI, Chroma, BM25,
archivos YAML y JSONL. Cambiar Chroma por otra vector DB, u OpenAI por otro proveedor, es
escribir un adaptador nuevo, sin tocar los casos de uso.

Cada puerto es chico y hace una sola cosa (segregación de interfaces): quien solo necesita
buscar no depende de los métodos para escribir el índice.
"""

from abc import ABC, abstractmethod
from typing import Protocol

from src.domain.models import Chunk, EmbeddingResult, LLMResponse, Prompt, RewriteResult, ScoredChunk


class Embedder(Protocol):
    """Convierte textos en vectores. Indexar y consultar deben usar el mismo modelo."""

    model: str

    def embed(self, texts: list[str]) -> EmbeddingResult: ...


class VectorSearch(Protocol):
    """Busca por similitud en un índice ya construido (solo lectura)."""

    embedding_model: str | None  # modelo con el que se creó el índice

    def similar(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        """IDs de chunks y similitud (mayor es mejor), el más parecido primero."""
        ...

    def chunks(self) -> list[Chunk]:
        """Todos los chunks guardados en el índice."""
        ...


class VectorIndexWriter(Protocol):
    """Construye el índice de una estrategia (lo usa solo la ingesta)."""

    def rebuild(self, chunks: list[Chunk], vectors: list[list[float]], embedding_model: str) -> int:
        """Reemplaza el índice por estos chunks. Devuelve cuántos quedaron indexados."""
        ...


class LexicalSearch(Protocol):
    """Busca por coincidencia de palabras (BM25 u otro)."""

    def rank(self, query: str) -> list[tuple[str, float]]:
        """IDs de chunks con puntaje mayor que 0, el mejor primero."""
        ...


class QueryRewriter(Protocol):
    """Genera variantes de una pregunta mal formulada (multi-query). Extra credit."""

    def rewrite(self, question: str) -> RewriteResult: ...


class Reranker(Protocol):
    """Reordena candidatos comparando la pregunta con cada chunk completo. Extra credit."""

    model: str

    def rerank(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Los mismos chunks, del más relevante al menos, con el puntaje del reranker."""
        ...


class ChunkingStrategy(Protocol):
    """Divide un documento en chunks. Cada estrategia es una clase nueva (abierto/cerrado)."""

    name: str

    def split(self, source: str, text: str) -> list[Chunk]: ...


class MetricsRecorder(Protocol):
    """Registra una métrica por consulta."""

    def record(self, entry: dict) -> None: ...


class PromptRepository(Protocol):
    def load(self, name: str) -> Prompt: ...


class LLMProvider(ABC):
    """Contrato de cada proveedor de LLM (OpenAI, Gemini, Anthropic).

    Es una clase abstracta y no un Protocol para que un proveedor que olvida complete() falle
    al crearse, no al usarse.
    """

    name: str
    model: str

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        """Envía un system prompt y un mensaje de usuario, y devuelve la respuesta."""
