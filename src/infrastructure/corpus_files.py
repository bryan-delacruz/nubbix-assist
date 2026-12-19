"""Lectura del corpus desde data/corpus/."""

from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB por documento


def load_corpus(corpus_dir: Path | None = None) -> dict[str, str]:
    """Devuelve {nombre del archivo: texto}, en orden alfabético para que los IDs sean estables."""
    folder = (corpus_dir or CORPUS_DIR).resolve()
    files = []
    for path in sorted(folder.glob("*.md")):
        resolved = path.resolve()
        if not resolved.is_relative_to(folder):
            raise ValueError(f"Archivo fuera del directorio de corpus: {path.name}")
        if not path.is_file():
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"El archivo {path.name} supera el límite de {MAX_FILE_BYTES} bytes")
        files.append(path)
    if not files:
        raise FileNotFoundError(f"No hay documentos .md en {folder}")
    return {path.name: path.read_text(encoding="utf-8").strip() for path in files}
