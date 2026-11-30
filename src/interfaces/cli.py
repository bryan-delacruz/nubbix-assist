"""CLI de Nubbix Assist: responde una pregunta con la documentación interna y cita las fuentes.

Uso:
    python -m src.main "¿Con cuánta anticipación tengo que pedir las vacaciones?"
    python -m src.main "¿Qué hago si me roban la notebook?" --strategy fixed --mode vector --top-k 5
    python -m src.main "plata internet casa" --rewrite --rerank       # extra credits

stdout recibe solo el JSON {user_question, system_answer, chunks_related}. Los avisos van a stderr.
Código de salida: 0 si respondió (también si respondió que no tiene la información), 1 si falló y
2 si falta configuración o el índice.
"""

import argparse
import json
import sys

from ingest.chunking import STRATEGIES
from src.application.retrieval import DEFAULT_TOP_K, MODES
from src.infrastructure.config import SUPPORTED_PROVIDERS
from src.interfaces.container import Container

DEFAULT_STRATEGY = "headings"  # la elegida con los evals (ver README, "Comparación de chunking")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser un entero mayor o igual a 1")
    return number


def parse_args(default_provider: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pregunta a Nubbix Assist.")
    parser.add_argument("question", help="Pregunta en texto libre")
    parser.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    parser.add_argument("--mode", choices=MODES, default="hybrid", help="Tipo de búsqueda")
    parser.add_argument("--top-k", type=positive_int, default=DEFAULT_TOP_K, help="Chunks que recibe el LLM")
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=default_provider)
    parser.add_argument("--rewrite", action="store_true", help="Extra credit: reformula la pregunta y busca con varias variantes")
    parser.add_argument("--rerank", action="store_true", help="Extra credit: reordena los candidatos con un cross-encoder local")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, container: Container | None = None) -> None:
    try:
        container = container or Container()
        args = parse_args(container.settings.default_provider, argv)
        answer = container.answer_question(args.strategy, args.provider, container.metrics(), rewrite=args.rewrite, rerank=args.rerank)
    except (ValueError, RuntimeError) as error:
        print(f"Error de configuración: {error}", file=sys.stderr)
        sys.exit(2)

    result = answer(args.question, mode=args.mode, top_k=args.top_k)
    print(json.dumps(result.response.model_dump(), ensure_ascii=False, indent=2))
    if result.dropped_citations:
        print(f"Aviso: se descartaron citas a chunks no recuperados: {', '.join(result.dropped_citations)}", file=sys.stderr)
    if result.status not in ("ok", "no_answer"):
        print(f"Falló ({result.status}): {result.error}", file=sys.stderr)
        sys.exit(1)
