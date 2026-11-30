"""Registro de métricas: una línea JSON por consulta en data/metrics.jsonl (append-only).

Cada línea responde: ¿cuándo?, ¿con qué estrategia, modo de búsqueda y modelo?, ¿funcionó?,
¿cuántos tokens de LLM y de embeddings consumió?, ¿cuánto tardó y cuánto costó?
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.pricing import estimate_cost

METRICS_PATH = Path(__file__).resolve().parent.parent / "data" / "metrics.jsonl"


def build_record(
    *,
    strategy: str,
    mode: str,
    top_k: int,
    provider: str,
    model: str,
    embedding_model: str,
    prompt_version: str,
    status: str,
    attempts: int,
    cited_chunks: int,
    input_tokens: int,
    output_tokens: int,
    embedding_tokens: int,
    latency_s: float,
) -> dict:
    llm_cost = estimate_cost(model, input_tokens, output_tokens)
    embedding_cost = estimate_cost(embedding_model, embedding_tokens, 0)
    cost = None if llm_cost is None or embedding_cost is None else round(llm_cost + embedding_cost, 8)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "strategy": strategy,
        "mode": mode,
        "top_k": top_k,
        "provider": provider,
        "model": model,
        "embedding_model": embedding_model,
        "prompt_version": prompt_version,
        "status": status,
        "attempts": attempts,
        "cited_chunks": cited_chunks,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "embedding_tokens": embedding_tokens,
        "latency_s": round(latency_s, 3),
        "cost_usd": cost,
    }


def log_request(record: dict, path: Path = METRICS_PATH) -> None:
    """Agrega una línea al final del archivo. Nunca modifica las líneas anteriores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
