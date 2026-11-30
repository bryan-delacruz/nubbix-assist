"""Orquestación de una consulta con un LLM falso: contrato JSON, citas, rechazo y errores."""

import json

import pytest

from src.assistant import ask, extract_json, resolve_citations
from src.prompts import load_prompt
from src.providers.base import LLMError, LLMRefusal, LLMResponse
from src.retriever import ScoredChunk
from src.schemas import LLMAnswer
from tests.conftest import FakeProvider, answer_json

QUESTION = "¿Con cuánta anticipación pido las vacaciones?"
VACATIONS = "hr_policies.md_0"


@pytest.fixture
def prompt():
    return load_prompt("answer")


def test_answer_with_citations(retriever, prompt):
    provider = FakeProvider(answer_json(f"Con 15 días de anticipación [{VACATIONS}].", [VACATIONS]))
    result = ask(QUESTION, retriever, provider, prompt, metrics_path=None)
    assert result.status == "ok"
    data = result.response.model_dump()
    assert set(data) == {"user_question", "system_answer", "chunks_related"}
    assert data["chunks_related"][0]["chunk_id"] == VACATIONS
    assert data["chunks_related"][0]["source"] == "hr_policies.md"
    assert "Licencias y Vacaciones" in data["chunks_related"][0]["content"]


def test_llm_only_sees_retrieved_chunks(retriever, prompt):
    provider = FakeProvider(answer_json("ok", []))
    result = ask(QUESTION, retriever, provider, prompt, top_k=2, metrics_path=None)
    sent = provider.calls[0]["user"]
    assert all(f"[{item.chunk.chunk_id}]" in sent for item in result.retrieved)
    assert len(result.retrieved) == 2
    assert QUESTION in sent


def test_citation_to_unretrieved_chunk_is_dropped(retriever, prompt):
    provider = FakeProvider(answer_json("Respuesta [it_manual.md_99].", ["it_manual.md_99"]))
    result = ask(QUESTION, retriever, provider, prompt, metrics_path=None)
    assert result.response.chunks_related == []
    assert result.dropped_citations == ["it_manual.md_99"]


def test_inline_citation_counts_even_if_missing_from_list(retriever, prompt):
    provider = FakeProvider(answer_json(f"Dato [{VACATIONS}].", []))
    result = ask(QUESTION, retriever, provider, prompt, metrics_path=None)
    assert [ref.chunk_id for ref in result.response.chunks_related] == [VACATIONS]


def test_refusal_has_no_chunks(retriever, prompt):
    provider = FakeProvider(answer_json(prompt.refusal, [VACATIONS]))
    result = ask("¿Hay estacionamiento?", retriever, provider, prompt, metrics_path=None)
    assert result.status == "no_answer"
    assert result.response.chunks_related == []


def test_invalid_json_is_retried_with_errors(retriever, prompt):
    provider = FakeProvider("no es json", answer_json("ok", []))
    result = ask(QUESTION, retriever, provider, prompt, metrics_path=None)
    assert result.status == "ok"
    assert result.attempts == 2
    assert "no era válida" in provider.calls[1]["user"]
    assert result.input_tokens == 200


def test_gives_up_after_max_attempts(retriever, prompt):
    result = ask(QUESTION, retriever, FakeProvider("x", "y"), prompt, metrics_path=None)
    assert result.status == "invalid_response"
    assert result.response.chunks_related == []


@pytest.mark.parametrize("error, status", [(LLMError("fake", "HTTP 500"), "api_error"), (LLMRefusal("fake", "no"), "llm_refused")])
def test_llm_errors_return_contract(retriever, prompt, error, status):
    result = ask(QUESTION, retriever, FakeProvider(error), prompt, metrics_path=None)
    assert result.status == status
    assert result.response.user_question == QUESTION


def test_embedding_error(retriever, prompt, monkeypatch):
    def broken(_texts):
        raise LLMError("openai", "HTTP 429")

    monkeypatch.setattr(retriever.embedder, "embed", broken)
    result = ask(QUESTION, retriever, FakeProvider(), prompt, metrics_path=None)
    assert result.status == "api_error" and "Embeddings" in result.error


@pytest.mark.parametrize("question", ["", "   ", "a" * 1001])
def test_invalid_input_never_calls_llm(retriever, prompt, question):
    provider = FakeProvider()
    assert ask(question, retriever, provider, prompt, metrics_path=None).status == "invalid_input"
    assert provider.calls == []


def test_writes_metrics_line(retriever, prompt, tmp_path):
    path = tmp_path / "metrics.jsonl"
    reply = LLMResponse(text=answer_json("ok", []), model="gpt-6-luna", input_tokens=1000, output_tokens=100)
    provider = FakeProvider(reply)
    provider.model = "gpt-6-luna"
    ask(QUESTION, retriever, provider, prompt, metrics_path=path)
    line = json.loads(path.read_text())
    assert line["strategy"] == "headings" and line["mode"] == "hybrid"
    assert line["embedding_tokens"] > 0
    assert line["cost_usd"] is None  # el modelo de embeddings falso no tiene precio


def test_extract_json_and_resolve_citations(retriever):
    assert json.loads(extract_json('```json\n{"a": 1}\n```')) == {"a": 1}
    assert extract_json("sin json") == "sin json"
    retrieved = retriever.search(QUESTION, top_k=3)
    first = retrieved[0].chunk.chunk_id
    answer = LLMAnswer(answer=f"x [{first}] y [{first}]", cited_chunks=[first, "nope.md_1"])
    cited, dropped = resolve_citations(answer, retrieved)
    assert [item.chunk.chunk_id for item in cited] == [first]  # sin repetidos
    assert dropped == ["nope.md_1"]
    assert isinstance(cited[0], ScoredChunk)


def test_partial_refusal_keeps_answer_and_citations(retriever, prompt):
    text = f"Te corresponden 10 días [{VACATIONS}]. Sobre el estacionamiento: {prompt.refusal}"
    result = ask(QUESTION + " ¿Y hay estacionamiento?", retriever, FakeProvider(answer_json(text, [VACATIONS])), prompt, metrics_path=None)
    assert result.status == "ok"
    assert [ref.chunk_id for ref in result.response.chunks_related] == [VACATIONS]


def test_refusal_with_extra_punctuation_still_counts(retriever, prompt):
    result = ask("¿Gimnasio?", retriever, FakeProvider(answer_json(f"  {prompt.refusal.rstrip('.')}  ", [])), prompt, metrics_path=None)
    assert result.status == "no_answer"


def test_dropped_citation_is_removed_from_text(retriever, prompt):
    text = f"Dato [{VACATIONS}] y otro [it_manual.md_99]."
    result = ask(QUESTION, retriever, FakeProvider(answer_json(text, [VACATIONS])), prompt, metrics_path=None)
    assert "it_manual.md_99" not in result.response.system_answer
    assert f"[{VACATIONS}]" in result.response.system_answer
