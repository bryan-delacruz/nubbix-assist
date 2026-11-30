"""Regla de dependencias de Clean Architecture: las capas internas no importan a las externas.

domain <- application <- infrastructure / interfaces <- ingest, evals
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# capa -> prefijos de módulos que NO puede importar
FORBIDDEN = {
    "src/domain": ("src.application", "src.infrastructure", "src.interfaces", "ingest", "evals", "chromadb", "openai", "rank_bm25", "anthropic", "google"),
    "src/application": ("src.infrastructure", "src.interfaces", "ingest", "evals", "chromadb", "openai", "rank_bm25", "anthropic", "google"),
    "src/infrastructure": ("src.application", "src.interfaces", "ingest", "evals"),
}


def imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


@pytest.mark.parametrize("layer, forbidden", FORBIDDEN.items())
def test_layer_does_not_depend_on_outer_layers(layer, forbidden):
    violations = [
        f"{path.relative_to(ROOT)} importa {module}"
        for path in (ROOT / layer).rglob("*.py")
        for module in imports(path)
        if module.startswith(forbidden)
    ]
    assert violations == []
