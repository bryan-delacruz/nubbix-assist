"""Ingesta de cero al índice: corpus -> chunks -> embeddings -> Chroma.

Uso:
    python -m ingest.ingest --strategy headings
    python -m ingest.ingest --strategy fixed
    python -m ingest.ingest --strategy all

Cada corrida borra y vuelve a crear la colección de esa estrategia, así el resultado es siempre
el mismo. Consultar no vuelve a indexar: lee el índice persistido en data/chroma/.
"""

import argparse
import time

from ingest.chunking import STRATEGIES, build_chunks
from src.config import load_settings
from src.embeddings import Embedder
from src.pricing import estimate_cost
from src.vector_store import CHROMA_DIR, DISTANCE, rebuild_collection


def ingest(strategy: str, embedder: Embedder) -> dict:
    started = time.perf_counter()
    chunks = build_chunks(strategy)
    result = embedder.embed([chunk.content for chunk in chunks])
    count = rebuild_collection(chunks, result.vectors, embedder.model)
    return {
        "strategy": strategy,
        "chunks": count,
        "dimensions": len(result.vectors[0]),
        "tokens": result.tokens,
        "cost_usd": estimate_cost(embedder.model, result.tokens, 0),
        "seconds": round(time.perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa el corpus en Chroma con la estrategia de chunking elegida.")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], required=True)
    args = parser.parse_args()
    settings = load_settings()
    embedder = Embedder(settings.openai_api_key, settings.embedding_model)
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    for strategy in strategies:
        report = ingest(strategy, embedder)
        print(
            f"{report['strategy']}: {report['chunks']} chunks indexados · {report['dimensions']} dimensiones · "
            f"{report['tokens']} tokens · ${report['cost_usd']:.6f} · {report['seconds']} s"
        )
    print(f"Índice en {CHROMA_DIR} (modelo {embedder.model}, distancia {DISTANCE})")


if __name__ == "__main__":
    main()
