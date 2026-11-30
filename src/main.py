"""CLI de Nubbix Assist: responde una pregunta con la documentación interna y cita las fuentes.

Uso:
    python -m src.main "¿Con cuánta anticipación tengo que pedir las vacaciones?"
    python -m src.main "¿Qué hago si me roban la notebook?" --strategy fixed --mode vector --top-k 5

stdout recibe solo el JSON {user_question, system_answer, chunks_related}. Los avisos van a stderr.
Código de salida: 0 si respondió (también si respondió que no tiene la información), 1 si falló.
"""

import argparse
import json
import sys

from ingest.chunking import STRATEGIES
from src.assistant import ask
from src.config import SUPPORTED_PROVIDERS, load_settings
from src.embeddings import Embedder
from src.prompts import load_prompt
from src.providers.factory import build_provider
from src.retriever import DEFAULT_TOP_K, MODES, Retriever

DEFAULT_STRATEGY = "headings"  # la elegida con los evals (ver README, "Comparación de chunking")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser un entero mayor o igual a 1")
    return number


def parse_args(default_provider: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pregunta a Nubbix Assist.")
    parser.add_argument("question", help="Pregunta en texto libre")
    parser.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    parser.add_argument("--mode", choices=MODES, default="hybrid", help="Tipo de búsqueda")
    parser.add_argument("--top-k", type=positive_int, default=DEFAULT_TOP_K, help="Chunks que recibe el LLM")
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=default_provider)
    return parser.parse_args()


def main() -> None:
    try:
        settings = load_settings()
        args = parse_args(settings.default_provider)
        retriever = Retriever(args.strategy, Embedder(settings.openai_api_key, settings.embedding_model))
        provider = build_provider(args.provider, settings)
        prompt = load_prompt("answer")
    except (ValueError, RuntimeError) as error:
        print(f"Error de configuración: {error}", file=sys.stderr)
        sys.exit(2)

    result = ask(args.question, retriever, provider, prompt, mode=args.mode, top_k=args.top_k)
    print(json.dumps(result.response.model_dump(), ensure_ascii=False, indent=2))
    if result.dropped_citations:
        print(f"Aviso: se descartaron citas a chunks no recuperados: {', '.join(result.dropped_citations)}", file=sys.stderr)
    if result.status not in ("ok", "no_answer"):
        print(f"Falló ({result.status}): {result.error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
