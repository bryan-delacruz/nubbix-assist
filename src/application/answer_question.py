"""Caso de uso: responder una pregunta con la documentación y citar las fuentes.

retrieval -> prompt con los chunks -> LLM -> validación -> JSON {user_question, system_answer,
chunks_related}. El LLM solo ve los chunks recuperados; las citas a chunks que no recibió se
descartan. Recibe sus dependencias ya construidas (inyección de dependencias): no crea clientes,
no lee archivos ni sabe dónde se guardan las métricas.
"""

import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from src.application.retrieval import DEFAULT_TOP_K, HybridRetriever
from src.domain.errors import LLMError, LLMRefusal
from src.domain.models import AssistResponse, LLMAnswer, Prompt, ScoredChunk, to_ref
from src.domain.ports import LLMProvider, MetricsRecorder
from src.domain.rules import build_context, extract_json, is_refusal, remove_citations, resolve_citations

MAX_ATTEMPTS = 2
MAX_QUESTION_CHARS = 1000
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


class AnswerQuestion:
    def __init__(self, retriever: HybridRetriever, llm: LLMProvider, prompt: Prompt, metrics: MetricsRecorder | None = None):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        self.metrics = metrics

    def __call__(self, question: str, mode: str = "hybrid", top_k: int = DEFAULT_TOP_K) -> AssistResult:
        started = time.perf_counter()
        question = question.strip()
        tokens_before = self.retriever.embedding_tokens
        rewrite_before = self.retriever.rewrite_tokens
        result = self._answer(question, mode, top_k)
        result.embedding_tokens = self.retriever.embedding_tokens - tokens_before
        # La reformulación (multi-query) también usa el LLM: sus tokens se suman al costo de la consulta.
        result.input_tokens += self.retriever.rewrite_tokens[0] - rewrite_before[0]
        result.output_tokens += self.retriever.rewrite_tokens[1] - rewrite_before[1]
        result.latency_s = time.perf_counter() - started
        if self.metrics is not None:
            self.metrics.record(self._metrics_entry(result, mode, top_k))
        return result

    def _metrics_entry(self, result: AssistResult, mode: str, top_k: int) -> dict:
        return {
            "strategy": self.retriever.strategy, "mode": mode, "top_k": top_k,
            "rewrite": self.retriever.rewriter is not None, "rerank": self.retriever.reranker is not None,
            "provider": self.llm.name, "model": self.llm.model, "embedding_model": self.retriever.embedder.model,
            "prompt_version": self.prompt.version, "status": result.status, "attempts": result.attempts,
            "cited_chunks": len(result.response.chunks_related), "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "embedding_tokens": result.embedding_tokens,
            "latency_s": result.latency_s,
        }

    def _answer(self, question: str, mode: str, top_k: int) -> AssistResult:
        def fallback(status: str, error: str, answer: str = ERROR_ANSWER, **extra) -> AssistResult:
            return AssistResult(AssistResponse(user_question=question, system_answer=answer, chunks_related=[]), status, error=error, **extra)

        if not question:
            return fallback("invalid_input", "La pregunta está vacía", "Escribe una pregunta sobre las políticas de Nubbix.")
        if len(question) > MAX_QUESTION_CHARS:
            return fallback("invalid_input", f"La pregunta supera {MAX_QUESTION_CHARS} caracteres",
                            "La pregunta es demasiado larga: resúmela en una o dos oraciones.")

        try:
            retrieved = self.retriever.search(question, mode=mode, top_k=top_k)
        except LLMError as error:
            return fallback("api_error", f"Embeddings: {error}")

        if not retrieved:
            refusal_text = self.prompt.refusal or ERROR_ANSWER
            return AssistResult(
                AssistResponse(user_question=question, system_answer=refusal_text, chunks_related=[]),
                status="no_answer",
                retrieved=[],
                attempts=0,
            )

        user = self.prompt.user.format(context=build_context(retrieved), question=question)
        input_tokens = output_tokens = 0
        errors = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            message = user if not errors else f"{user}\n\nTu respuesta anterior no era válida ({errors}). Devuelve solo el objeto JSON pedido."
            try:
                reply = self.llm.complete(self.prompt.system, message, self.prompt.max_tokens)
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

            refused = is_refusal(answer.answer, self.prompt.refusal)
            cited, dropped = ([], []) if refused else resolve_citations(answer, retrieved)
            response = AssistResponse(
                user_question=question,
                system_answer=remove_citations(answer.answer, dropped),
                chunks_related=[to_ref(item) for item in cited],
            )
            return AssistResult(response, "no_answer" if refused else "ok", retrieved, attempt, input_tokens, output_tokens, dropped_citations=dropped)

        return fallback("invalid_response", f"El modelo no devolvió el JSON pedido: {errors}", retrieved=retrieved,
                        attempts=MAX_ATTEMPTS, input_tokens=input_tokens, output_tokens=output_tokens)
