"""Piezas compartidas por los tests. Ningún test llama a una API real.

- FakeProvider: LLM falso que devuelve respuestas preparadas en orden.
- FakeEmbedder: embeddings deterministas por palabras (bolsa de palabras con hash). Dos textos
  que comparten palabras quedan cerca, así la búsqueda vectorial se comporta de forma creíble.
- index: un índice de Chroma real, armado con el corpus y el FakeEmbedder en una carpeta
  temporal. El índice real de data/chroma/ no se toca.
- container: la composition root real, con el FakeEmbedder y el índice temporal.
"""

import hashlib
import json
import math

import pytest

from ingest.chunking import STRATEGIES, build_chunks
from src.domain.models import EmbeddingResult, LLMResponse
from src.domain.ports import LLMProvider
from src.infrastructure.bm25_index import tokenize
from src.infrastructure.chroma_index import ChromaIndex
from src.infrastructure.config import load_settings
from src.interfaces.container import Container

DIMENSIONS = 512


class FakeProvider(LLMProvider):
    """Devuelve las respuestas preparadas en orden y anota cada llamada.

    Cada respuesta puede ser un texto, un LLMResponse o una excepción para lanzar.
    """

    name = "fake"
    model = "fake-1"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def complete(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        answer = self.answers[len(self.calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, LLMResponse):
            return answer
        return LLMResponse(text=answer, model=self.model, input_tokens=100, output_tokens=20)


class FakeEmbedder:
    name = "fake"
    model = "fake-embedding"

    def __init__(self):
        self.calls = 0

    def vector(self, text: str) -> list[float]:
        values = [0.0] * DIMENSIONS
        for token in tokenize(text):
            values[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    def embed(self, texts: list[str]) -> EmbeddingResult:
        self.calls += 1
        return EmbeddingResult(vectors=[self.vector(text) for text in texts], tokens=sum(len(t.split()) for t in texts))


def answer_json(answer: str, cited: list[str]) -> str:
    return json.dumps({"answer": answer, "cited_chunks": cited}, ensure_ascii=False)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def index(tmp_path, embedder):
    """Índice de Chroma de las 2 estrategias en una carpeta temporal."""
    path = tmp_path / "chroma"
    for strategy in STRATEGIES:
        chunks = build_chunks(strategy)
        ChromaIndex(strategy, path).rebuild(chunks, embedder.embed([c.content for c in chunks]).vectors, embedder.model)
    return path


@pytest.fixture
def container(index, embedder, monkeypatch):
    monkeypatch.setattr("src.infrastructure.config.load_dotenv", lambda: None)  # no leer el .env real
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    built = Container(settings=load_settings(), index_dir=index)
    built._embedder = embedder
    return built


@pytest.fixture
def retriever(container):
    return container.retriever("headings")
