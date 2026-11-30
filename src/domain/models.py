"""Entidades del dominio. No dependen de ninguna librería externa salvo Pydantic para el contrato JSON."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<documento>_<n>", por ejemplo "hr_policies.md_0"
    source: str  # documento de origen
    section: str  # sección donde empieza el chunk
    strategy: str  # estrategia de chunking que lo generó
    content: str  # texto que se indexa y que ve el LLM


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # el puntaje del modo usado: coseno, BM25 o RRF
    vector_rank: int | None = None  # posición (desde 1) en el ranking vectorial, si se calculó
    lexical_rank: int | None = None  # posición (desde 1) en el ranking léxico, si se calculó


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    tokens: int  # tokens cobrados (para el costo)


@dataclass(frozen=True)
class RewriteResult:
    queries: list[str]  # la pregunta original primero, después las variantes
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """Lo que devuelve cualquier proveedor de LLM, en el mismo formato."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    truncated: bool = False  # True si el modelo cortó la respuesta por llegar a max_tokens


class Prompt(BaseModel):
    """Un prompt versionado: instrucciones del sistema, plantilla del mensaje y límites."""

    model_config = ConfigDict(extra="forbid")

    version: str
    description: str
    max_tokens: int
    system: str
    user: str
    refusal: str | None = None


# --- Contrato de salida del asistente ---

class ChunkRef(BaseModel):
    """Un chunk citado. chunk_id y source permiten rastrear la cita hasta el documento."""

    chunk_id: str
    source: str
    section: str
    content: str
    score: float = Field(description="Puntaje del retrieval (RRF en modo híbrido)")


class AssistResponse(BaseModel):
    """Contrato de salida: {user_question, system_answer, chunks_related}."""

    user_question: str
    system_answer: str
    chunks_related: list[ChunkRef]


class LLMAnswer(BaseModel):
    """Lo que el prompt de respuesta le pide devolver al LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    cited_chunks: list[str]


def to_ref(item: ScoredChunk) -> ChunkRef:
    chunk = item.chunk
    return ChunkRef(chunk_id=chunk.chunk_id, source=chunk.source, section=chunk.section, content=chunk.content, score=item.score)
