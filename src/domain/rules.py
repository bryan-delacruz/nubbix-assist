"""Reglas de negocio puras: fusión de rankings, citas y rechazo. Sin I/O ni librerías externas."""

import json
import re

from src.domain.models import LLMAnswer, ScoredChunk

# k = 60 es el valor del paper original de RRF (Cormack et al., 2009): suaviza la diferencia
# entre el puesto 1 y el 2 para que un solo ranking no domine.
RRF_K = 60
CITATION = re.compile(r"\[([\w.\-]+\.md_\d+)\]")


def reciprocal_rank_fusion(rankings: list[list[str]], weights: list[float] | None = None, k: int = RRF_K) -> dict[str, float]:
    """Combina rankings de IDs (el mejor primero) en un puntaje por ID: Σ peso / (k + posición).

    Solo usa posiciones, no puntajes: el coseno (0 a 1) y BM25 (sin tope) no son comparables.
    """
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + position)
    return scores


def resolve_citations(answer: LLMAnswer, retrieved: list[ScoredChunk]) -> tuple[list[ScoredChunk], list[str]]:
    """Chunks citados (en cited_chunks o entre corchetes en el texto), en orden y sin repetir.

    Devuelve (citados válidos, IDs descartados porque no estaban entre los recuperados): el
    modelo no puede citar algo que no leyó.
    """
    by_id = {item.chunk.chunk_id: item for item in retrieved}
    cited, dropped = [], []
    for chunk_id in [*answer.cited_chunks, *CITATION.findall(answer.answer)]:
        if chunk_id in by_id and by_id[chunk_id] not in cited:
            cited.append(by_id[chunk_id])
        elif chunk_id not in by_id and chunk_id not in dropped:
            dropped.append(chunk_id)
    return cited, dropped


def remove_citations(answer: str, chunk_ids: list[str]) -> str:
    """Quita del texto las citas [id] que no se pueden rastrear."""
    for chunk_id in chunk_ids:
        answer = answer.replace(f" [{chunk_id}]", "").replace(f"[{chunk_id}]", "")
    return answer


def normalize_text(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def is_refusal(answer: str, refusal: str | None) -> bool:
    """Rechazo total: la respuesta es solo la frase de rechazo.

    Una respuesta de varias partes puede incluir la frase para la parte que falta y seguir
    siendo una respuesta válida con citas: esa no cuenta como rechazo.
    """
    return bool(refusal) and normalize_text(answer) == normalize_text(refusal)


def build_context(chunks: list[ScoredChunk]) -> str:
    """Los chunks como texto para el prompt, cada uno con su ID para poder citarlo."""
    return "\n\n".join(
        f"[{item.chunk.chunk_id}] ({item.chunk.source} > {item.chunk.section})\n{item.chunk.content}" for item in chunks
    )


def extract_json(text: str) -> str:
    """Saca el objeto JSON aunque venga con ```json o texto alrededor."""
    start = text.find("{")
    if start == -1:
        return text
    try:
        _, end = json.JSONDecoder().raw_decode(text, start)
        return text[start:end]
    except json.JSONDecodeError:
        end = text.rfind("}")
        return text[start:end + 1] if end > start else text
