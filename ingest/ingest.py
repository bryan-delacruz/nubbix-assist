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

from ingest.chunking import STRATEGIES, get_strategy
from src.infrastructure.chroma_index import CHROMA_DIR, DISTANCE
from src.infrastructure.corpus_files import load_corpus
from src.infrastructure.pricing import estimate_cost
from src.interfaces.container import Container


def main(argv: list[str] | None = None, container: Container | None = None) -> None:
    parser = argparse.ArgumentParser(description="Indexa el corpus en Chroma con la estrategia de chunking elegida.")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], required=True)
    args = parser.parse_args(argv)
    container = container or Container()
    corpus = load_corpus()
    model = container.embedder().model
    for name in STRATEGIES if args.strategy == "all" else (args.strategy,):
        started = time.perf_counter()
        report = container.ingest_corpus(name)(corpus, get_strategy(name))
        cost = estimate_cost(model, report.tokens, 0)
        print(
            f"{report.strategy}: {report.chunks} chunks indexados · {report.dimensions} dimensiones · "
            f"{report.tokens} tokens · {'$' + format(cost, '.6f') if cost is not None else 'costo desconocido'} · "
            f"{time.perf_counter() - started:.2f} s"
        )
    print(f"Índice en {container.index_dir or CHROMA_DIR} (modelo {model}, distancia {DISTANCE})")


if __name__ == "__main__":
    main()
