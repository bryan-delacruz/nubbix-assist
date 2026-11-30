"""Caso de uso AnswerQuestion con un LLM falso: contrato JSON, citas, rechazo, errores y métricas."""

import json

import pytest

from src.application.answer_question import AnswerQuestion
from src.domain.errors import LLMError, LLMRefusal
from src.domain.models import LLMAnswer, LLMResponse, ScoredChunk
from src.domain.rules import extract_json, resolve_citations
from src.infrastructure.jsonl_metrics import JsonlMetricsRecorder
from src.infrastructure.yaml_prompts import load_prompt
from tests.conftest import FakeProvider, answer_json

QUESTION = "¿Con cuánta anticipación pido las vacaciones?"
VACATIONS = "hr_policies.md_0"


@pytest.fixture
def prompt():
    return load_prompt("answer")


def ask(retriever, provider, prompt, question=QUESTION, metrics=None, **options):
    return AnswerQuestion(retriever, provider, prompt, metrics)(question, **options)


def test_answer_with_citations(retriever, prompt):
    provider = FakeProvider(answer_json(f"Con 15 días de anticipación [{VACATIONS}].", [VACATIONS]))
    result = ask(retriever, provider, prompt)
    assert result.status == "ok"
    data = result.response.model_dump()
    assert set(data) == {"user_question", "system_answer", "chunks_related"}
    assert data["chunks_related"][0]["chunk_id"] == VACATIONS
    assert data["chunks_related"][0]["source"] == "hr_policies.md"
    assert "Licencias y Vacaciones" in data["chunks_related"][0]["content"]


def test_llm_only_sees_retrieved_chunks(retriever, prompt):
    provider = FakeProvider(answer_json("ok", []))
    result = ask(retriever, provider, prompt, top_k=2)
    sent = provider.calls[0]["user"]
    assert all(f"[{item.chunk.chunk_id}]" in sent for item in result.retrieved)
    assert len(result.retrieved) == 2
    assert QUESTION in sent


def test_citation_to_unretrieved_chunk_is_dropped(retriever, prompt):
    provider = FakeProvider(answer_json("Respuesta [it_manual.md_99].", ["it_manual.md_99"]))
    result = ask(retriever, provider, prompt)
    assert result.response.chunks_related == []
    assert result.dropped_citations == ["it_manual.md_99"]


def test_inline_citation_counts_even_if_missing_from_list(retriever, prompt):
    result = ask(retriever, FakeProvider(answer_json(f"Dato [{VACATIONS}].", [])), prompt)
    assert [ref.chunk_id for ref in result.response.chunks_related] == [VACATIONS]


def test_refusal_has_no_chunks(retriever, prompt):
    result = ask(retriever, FakeProvider(answer_json(prompt.refusal, [VACATIONS])), prompt, question="¿Hay estacionamiento?")
    assert result.status == "no_answer"
    assert result.response.chunks_related == []


def test_partial_refusal_keeps_answer_and_citations(retriever, prompt):
    text = f"Te corresponden 10 días [{VACATIONS}]. Sobre el estacionamiento: {prompt.refusal}"
    result = ask(retriever, FakeProvider(answer_json(text, [VACATIONS])), prompt, question=QUESTION + " ¿Y hay estacionamiento?")
    assert result.status == "ok"
    assert [ref.chunk_id for ref in result.response.chunks_related] == [VACATIONS]


def test_refusal_with_extra_punctuation_still_counts(retriever, prompt):
    result = ask(retriever, FakeProvider(answer_json(f"  {prompt.refusal.rstrip('.')}  ", [])), prompt, question="¿Gimnasio?")
    assert result.status == "no_answer"


def test_dropped_citation_is_removed_from_text(retriever, prompt):
    text = f"Dato [{VACATIONS}] y otro [it_manual.md_99]."
    result = ask(retriever, FakeProvider(answer_json(text, [VACATIONS])), prompt)
    assert "it_manual.md_99" not in result.response.system_answer
    assert f"[{VACATIONS}]" in result.response.system_answer


def test_invalid_json_is_retried_with_errors(retriever, prompt):
    provider = FakeProvider("no es json", answer_json("ok", []))
    result = ask(retriever, provider, prompt)
    assert result.status == "ok"
    assert result.attempts == 2
    assert "no era válida" in provider.calls[1]["user"]
    assert result.input_tokens == 200


def test_gives_up_after_max_attempts(retriever, prompt):
    result = ask(retriever, FakeProvider("x", "y"), prompt)
    assert result.status == "invalid_response"
    assert result.response.chunks_related == []


@pytest.mark.parametrize("error, status", [(LLMError("fake", "HTTP 500"), "api_error"), (LLMRefusal("fake", "no"), "llm_refused")])
def test_llm_errors_return_contract(retriever, prompt, error, status):
    result = ask(retriever, FakeProvider(error), prompt)
    assert result.status == status
    assert result.response.user_question == QUESTION


def test_embedding_error(retriever, prompt, monkeypatch):
    def broken(_texts):
        raise LLMError("openai", "HTTP 429")

    monkeypatch.setattr(retriever.embedder, "embed", broken)
    result = ask(retriever, FakeProvider(), prompt)
    assert result.status == "api_error" and "Embeddings" in result.error


@pytest.mark.parametrize("question", ["", "   ", "a" * 1001])
def test_invalid_input_never_calls_llm(retriever, prompt, question):
    provider = FakeProvider()
    assert ask(retriever, provider, prompt, question=question).status == "invalid_input"
    assert provider.calls == []


def test_records_metrics_through_the_port(retriever, prompt, tmp_path):
    path = tmp_path / "metrics.jsonl"
    reply = LLMResponse(text=answer_json("ok", []), model="gpt-6-luna", input_tokens=1000, output_tokens=100)
    provider = FakeProvider(reply)
    provider.model = "gpt-6-luna"
    ask(retriever, provider, prompt, metrics=JsonlMetricsRecorder(path))
    line = json.loads(path.read_text())
    assert line["strategy"] == "headings" and line["mode"] == "hybrid"
    assert line["embedding_tokens"] > 0 and "timestamp" in line
    assert line["cost_usd"] is None  # el modelo de embeddings falso no tiene precio


def test_any_metrics_recorder_works(retriever, prompt):
    class Spy:
        def __init__(self):
            self.entries = []

        def record(self, entry):
            self.entries.append(entry)

    spy = Spy()
    ask(retriever, FakeProvider(answer_json("ok", [])), prompt, metrics=spy)
    assert len(spy.entries) == 1 and spy.entries[0]["status"] == "ok"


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
