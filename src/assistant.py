"""Orquestación de una consulta: retrieval -> prompt con los chunks -> LLM -> JSON con citas.

El LLM solo ve los chunks recuperados. Su respuesta se valida con Pydantic y las citas se
filtran: un ID que no estaba entre los chunks recuperados se descarta (el modelo no puede citar
algo que no leyó). chunks_related contiene solo los chunks citados.
"""

import json
import re
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from src.metrics import METRICS_PATH, build_record, log_request
from src.prompts import Prompt
from src.providers.base import LLMError, LLMProvider, LLMRefusal
from src.retriever import DEFAULT_TOP_K, Retriever, ScoredChunk
from src.schemas import AssistResponse, ChunkRef, LLMAnswer

MAX_ATTEMPTS = 2
MAX_QUESTION_CHARS = 1000
CITATION = re.compile(r"\[([\w.\-]+\.md_\d+)\]")
ERROR_ANSWER = "No pude responder en este momento. Intenta de nuevo o consulta a People, IT o Finance."


@dataclass
class AssistResult:
    response: AssistResponse
    # "ok" | "no_answer" (rechazo honesto) | "invalid_input" | "invalid_response" | "api_error" | "llm_refused"
    status: str
    retrieved: list[ScoredChunk] = field(default_factory=list)
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    latency_s: float = 0.0
    dropped_citations: list[str] = field(default_factory=list)  # IDs citados que no estaban en el contexto
    error: str | None = None


def build_context(chunks: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[{item.chunk.chunk_id}] ({item.chunk.source} > {item.chunk.section})\n{item.chunk.content}" for item in chunks
    )


def extract_json(text: str) -> str:
    """Saca el objeto JSON aunque venga con ```json o texto alrededor."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def resolve_citations(answer: LLMAnswer, retrieved: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
    """Chunks citados (en cited_chunks o entre corchetes en el texto), en orden y sin repetir.

    Devuelve (citados válidos, IDs descartados porque no estaban entre los recuperados).
    """
    by_id = {item.chunk.chunk_id: item for item in retrieved}
    cited, dropped = [], []
    for chunk_id in [*answer.cited_chunks, *CITATION.findall(answer.answer)]:
        if chunk_id in by_id and by_id[chunk_id] not in cited:
            cited.append(by_id[chunk_id])
        elif chunk_id not in by_id and chunk_id not in dropped:
            dropped.append(chunk_id)
    return cited, dropped


def to_ref(item: ScoredChunk) -> ChunkRef:
    chunk = item.chunk
    return ChunkRef(chunk_id=chunk.chunk_id, source=chunk.source, section=chunk.section, content=chunk.content, score=item.score)


def normalize_text(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def is_refusal(answer: str, prompt: Prompt) -> bool:
    """Rechazo total: la respuesta es solo la frase de rechazo.

    Una respuesta de varias partes puede incluir la frase para la parte que falta (regla 3 del
    prompt) y seguir siendo una respuesta válida con citas: esa no cuenta como rechazo.
    """
    return bool(prompt.refusal) and normalize_text(answer) == normalize_text(prompt.refusal)


def remove_citations(answer: str, chunk_ids: list[str]) -> str:
    """Quita del texto las citas [id] que no se pueden rastrear (chunks que el modelo no recibió)."""
    for chunk_id in chunk_ids:
        answer = answer.replace(f" [{chunk_id}]", "").replace(f"[{chunk_id}]", "")
    return answer


def ask(
    question: str,
    retriever: Retriever,
    provider: LLMProvider,
    prompt: Prompt,
    mode: str = "hybrid",
    top_k: int = DEFAULT_TOP_K,
    metrics_path=...,
) -> AssistResult:
    """Responde una pregunta. metrics_path=None no registra; por defecto escribe en data/metrics.jsonl."""
    started = time.perf_counter()
    question = question.strip()
    tokens_before = retriever.embedding_tokens
    result = _ask(question, retriever, provider, prompt, mode, top_k)
    result.embedding_tokens = retriever.embedding_tokens - tokens_before
    result.latency_s = time.perf_counter() - started
    if metrics_path is ...:
        metrics_path = METRICS_PATH  # se lee al llamar, así los tests pueden redirigirlo
    if metrics_path is not None:
        log_request(build_record(
            strategy=retriever.strategy, mode=mode, top_k=top_k, provider=provider.name, model=provider.model,
            embedding_model=retriever.embedder.model, prompt_version=prompt.version, status=result.status,
            attempts=result.attempts, cited_chunks=len(result.response.chunks_related),
            input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            embedding_tokens=result.embedding_tokens, latency_s=result.latency_s,
        ), metrics_path)
    return result


def _ask(question: str, retriever: Retriever, provider: LLMProvider, prompt: Prompt, mode: str, top_k: int) -> AssistResult:
    def fallback(status: str, error: str, answer: str = ERROR_ANSWER, **extra) -> AssistResult:
        return AssistResult(AssistResponse(user_question=question, system_answer=answer, chunks_related=[]), status, error=error, **extra)

    if not question:
        return fallback("invalid_input", "La pregunta está vacía", "Escribe una pregunta sobre las políticas de Nubbix.")
    if len(question) > MAX_QUESTION_CHARS:
        return fallback("invalid_input", f"La pregunta supera {MAX_QUESTION_CHARS} caracteres", "La pregunta es demasiado larga: resúmela en una o dos oraciones.")

    try:
        retrieved = retriever.search(question, mode=mode, top_k=top_k)
    except LLMError as error:
        return fallback("api_error", f"Embeddings: {error}")

    user = prompt.user.format(context=build_context(retrieved), question=question)
    input_tokens = output_tokens = 0
    errors = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        message = user if not errors else f"{user}\n\nTu respuesta anterior no era válida ({errors}). Devuelve solo el objeto JSON pedido."
        try:
            reply = provider.complete(prompt.system, message, prompt.max_tokens)
        except LLMRefusal as error:
            return fallback("llm_refused", str(error), retrieved=retrieved, attempts=attempt, input_tokens=input_tokens, output_tokens=output_tokens)
        except LLMError as error:
            return fallback("api_error", str(error), retrieved=retrieved, attempts=attempt, input_tokens=input_tokens, output_tokens=output_tokens)
        input_tokens += reply.input_tokens
        output_tokens += reply.output_tokens
        try:
            answer = LLMAnswer.model_validate_json(extract_json(reply.text))
        except ValidationError as error:
            errors = "; ".join(f"{'.'.join(map(str, item['loc'])) or 'json'}: {item['msg']}" for item in error.errors())
            continue

        refused = is_refusal(answer.answer, prompt)
        cited, dropped = ([], []) if refused else resolve_citations(answer, retrieved)
        text = remove_citations(answer.answer, dropped)
        response = AssistResponse(user_question=question, system_answer=text, chunks_related=[to_ref(item) for item in cited])
        return AssistResult(
            response, "no_answer" if refused else "ok", retrieved, attempt, input_tokens, output_tokens,
            dropped_citations=dropped,
        )

    return fallback("invalid_response", f"El modelo no devolvió el JSON pedido: {errors}", retrieved=retrieved,
                    attempts=MAX_ATTEMPTS, input_tokens=input_tokens, output_tokens=output_tokens)


if __name__ == "__main__":
    print(json.dumps({"ejemplo": "usa python -m src.main \"tu pregunta\""}, ensure_ascii=False))
