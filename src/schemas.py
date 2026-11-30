"""Contratos JSON: la salida del asistente y la respuesta interna del LLM."""

from pydantic import BaseModel, ConfigDict, Field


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
    """Lo que el prompt le pide devolver al LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    cited_chunks: list[str]
