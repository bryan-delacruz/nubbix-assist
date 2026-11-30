"""Dos estrategias de chunking sobre el mismo corpus.

- headings: un chunk por sección "##". Respeta la estructura del documento: cada chunk es un
  tema completo (por ejemplo, "Licencias y Vacaciones"). Chunks de tamaño variable.
- fixed: ventanas de tamaño fijo (CHUNK_SIZE caracteres) con solapamiento (CHUNK_OVERLAP),
  cortadas en límites de palabra y sin mirar los encabezados. Una ventana puede empezar a mitad
  de una sección o abarcar dos. Para que se entienda sola, se le antepone el título del
  documento y el de la sección donde empieza.

Uso (para leer los chunks antes de indexar):
    python -m ingest.chunking --strategy headings
    python -m ingest.chunking --strategy fixed
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"
STRATEGIES = ("headings", "fixed")

# Tamaño de cada ventana de la estrategia fixed. Una sección del corpus ocupa entre 300 y 650
# caracteres: con 400, la mayoría de las secciones queda partida en 2 ventanas, que es lo que
# diferencia a esta estrategia de headings. 100 de solapamiento (25 %) evita que una regla
# corta (por ejemplo, "Matrimonio: 10 días corridos") quede cortada entre dos ventanas.
CHUNK_SIZE = 400
CHUNK_OVERLAP = 100

SECTION = re.compile(r"^## (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<documento>_<n>", por ejemplo "hr_policies.md_0"
    source: str  # documento de origen
    section: str  # sección donde empieza el chunk
    strategy: str
    content: str  # texto que se indexa y que ve el LLM


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> dict[str, str]:
    """Devuelve {nombre del archivo: texto}, en orden alfabético para que los IDs sean estables."""
    files = sorted(corpus_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No hay documentos .md en {corpus_dir}")
    return {path.name: path.read_text(encoding="utf-8").strip() for path in files}


def document_title(text: str) -> str:
    first_line = text.splitlines()[0]
    return first_line.lstrip("# ").strip()


def sections(text: str) -> list[tuple[str, int, int]]:
    """Lista de (título de la sección, inicio, fin) en el texto del documento."""
    matches = list(SECTION.finditer(text))
    return [
        (match.group(1).strip(), match.start(), matches[i + 1].start() if i + 1 < len(matches) else len(text))
        for i, match in enumerate(matches)
    ]


def section_at(text: str, position: int) -> str:
    """Título de la sección que contiene esa posición del texto."""
    current = ""
    for title, start, _ in sections(text):
        if start <= position:
            current = title
    return current


def chunk_by_headings(source: str, text: str) -> list[Chunk]:
    title = document_title(text)
    return [
        Chunk(
            chunk_id=f"{source}_{n}",
            source=source,
            section=section,
            strategy="headings",
            content=f"# {title}\n{text[start:end].strip()}",
        )
        for n, (section, start, end) in enumerate(sections(text))
    ]


def word_boundary(text: str, position: int) -> int:
    """Corre la posición hacia atrás hasta un espacio o salto de línea, para no cortar palabras."""
    if position >= len(text):
        return len(text)
    boundary = max(text.rfind(" ", 0, position), text.rfind("\n", 0, position))
    return boundary if boundary > 0 else position


def chunk_by_fixed_size(source: str, text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("El solapamiento debe ser menor que el tamaño del chunk")
    title = document_title(text)
    body_start = text.find("\n") + 1  # el título del documento ya va en el prefijo de cada chunk
    chunks, start = [], body_start
    while start < len(text):
        while start < len(text) and text[start].isspace():  # no empezar en un salto de línea
            start += 1
        if start >= len(text):
            break
        end = word_boundary(text, start + size)
        if end - start < size // 2:  # una palabra muy larga (por ejemplo, una URL): cortar en el tamaño exacto
            end = min(start + size, len(text))
        section = section_at(text, start)
        window = text[start:end].strip()
        chunks.append(Chunk(
            chunk_id=f"{source}_{len(chunks)}",
            source=source,
            section=section,
            strategy="fixed",
            content=f"# {title} > {section}\n{window}",
        ))
        if end >= len(text):
            break
        next_start = word_boundary(text, end - overlap) + 1
        # Si retroceder hasta un límite de palabra no deja avanzar al menos medio paso, se solapa
        # exactamente `overlap` caracteres aunque se corte una palabra.
        start = next_start if next_start >= start + (size - overlap) // 2 else end - overlap
    return chunks


def build_chunks(strategy: str, corpus: dict[str, str] | None = None) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Estrategia desconocida: {strategy}. Opciones: {', '.join(STRATEGIES)}")
    corpus = corpus if corpus is not None else load_corpus()
    splitter = chunk_by_headings if strategy == "headings" else chunk_by_fixed_size
    return [chunk for source, text in corpus.items() for chunk in splitter(source, text)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Muestra los chunks de una estrategia, sin indexar.")
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    args = parser.parse_args()
    chunks = build_chunks(args.strategy)
    for chunk in chunks:
        print(f"\n--- {chunk.chunk_id} · {chunk.section} · {len(chunk.content)} caracteres")
        print(chunk.content)
    sizes = [len(chunk.content) for chunk in chunks]
    print(f"\n{len(chunks)} chunks · tamaño mínimo {min(sizes)}, medio {sum(sizes) // len(sizes)}, máximo {max(sizes)} caracteres")


if __name__ == "__main__":
    main()
