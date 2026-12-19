"""Adaptador de métricas: una línea JSON por consulta en data/metrics.jsonl (append-only).

Implementa el puerto MetricsRecorder. Agrega lo que el caso de uso no tiene por qué saber: la
fecha y el costo, calculado con los precios de src/infrastructure/pricing.py.
"""

import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path

from src.infrastructure.pricing import estimate_cost

METRICS_PATH = Path(__file__).resolve().parents[2] / "data" / "metrics.jsonl"


def build_record(entry: dict) -> dict:
    """entry: los campos que arma el caso de uso (estrategia, modo, tokens, latencia, ...)."""
    llm_cost = estimate_cost(entry["model"], entry["input_tokens"], entry["output_tokens"])
    embedding_cost = estimate_cost(entry["embedding_model"], entry["embedding_tokens"], 0)
    cost = None if llm_cost is None or embedding_cost is None else round(llm_cost + embedding_cost, 8)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **entry,
        "latency_s": round(entry["latency_s"], 3),
        "cost_usd": cost,
    }


def log_request(record: dict, path: Path = METRICS_PATH) -> None:
    """Agrega una línea al final del archivo. Nunca modifica las líneas anteriores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        try:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
        finally:
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)


class JsonlMetricsRecorder:
    def __init__(self, path: Path | None = None):
        self.path = path

    def record(self, entry: dict) -> None:
        log_request(build_record(entry), self.path or METRICS_PATH)
