"""Lectura del corpus desde data/corpus/."""

from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"


def load_corpus(corpus_dir: Path | None = None) -> dict[str, str]:
    """Devuelve {nombre del archivo: texto}, en orden alfabético para que los IDs sean estables."""
    folder = corpus_dir or CORPUS_DIR
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No hay documentos .md en {folder}")
    return {path.name: path.read_text(encoding="utf-8").strip() for path in files}
