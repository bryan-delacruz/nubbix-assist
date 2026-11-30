"""Prompts, configuración, precios, métricas, embeddings, ingesta y CLI."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from ingest import ingest as ingest_module
from src import main as main_module
from src.config import load_settings, mask
from src.embeddings import Embedder
from src.metrics import build_record, log_request
from src.pricing import PRICES, estimate_cost
from src.prompts import load_prompt
from src.providers.base import LLMError
from tests.conftest import FakeProvider, answer_json

REQUEST = httpx.Request("POST", "https://api.example.com")


# --- Prompts ---

@pytest.mark.parametrize("name", ["answer", "judge"])
def test_prompts_load(name):
    prompt = load_prompt(name)
    assert prompt.max_tokens > 0 and "{question}" in prompt.user


def test_refusal_is_injected_once():
    prompt = load_prompt("answer")
    assert prompt.refusal in prompt.system and "{refusal}" not in prompt.system


@pytest.mark.parametrize("name", ["nope", "../.env", "answer.yaml"])
def test_unknown_prompt(name):
    with pytest.raises(ValueError, match="No existe el prompt"):
        load_prompt(name)


# --- Config y precios ---

def test_settings_defaults(monkeypatch):
    for name in ["LLM_PROVIDER", "EMBEDDING_MODEL", "OPENAI_MODEL"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)
    settings = load_settings()
    assert settings.default_provider == "openai"
    assert settings.embedding_model == "text-embedding-3-small"


def test_settings_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    with pytest.raises(ValueError):
        load_settings()


def test_mask():
    assert mask("sk-proj-secreto") == "sk-pro…" and mask(None) == "(no configurada)"


def test_embedding_price():
    assert PRICES["text-embedding-3-small"].input_per_mtok == 0.02
    assert estimate_cost("text-embedding-3-small", 1_000_000, 0) == pytest.approx(0.02)
    assert estimate_cost("modelo-x", 1, 1) is None


def test_metrics_record(tmp_path):
    record = build_record(
        strategy="headings", mode="hybrid", top_k=4, provider="openai", model="gpt-6-luna",
        embedding_model="text-embedding-3-small", prompt_version="answer-v1", status="ok", attempts=1,
        cited_chunks=2, input_tokens=1000, output_tokens=100, embedding_tokens=1_000, latency_s=1.23456,
    )
    assert record["cost_usd"] == pytest.approx((1000 * 0.10 + 100 * 0.50 + 1000 * 0.02) / 1_000_000)
    assert record["latency_s"] == 1.235
    path = tmp_path / "m" / "metrics.jsonl"
    log_request(record, path)
    log_request(record, path)
    assert len(path.read_text().splitlines()) == 2


# --- Embeddings con el SDK simulado ---

@pytest.fixture
def real_embedder():
    embedder = Embedder(api_key="test-key", model="text-embedding-3-small")
    embedder.client = MagicMock()
    return embedder


def test_embedder_keeps_order_and_counts_tokens(real_embedder):
    real_embedder.client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=1, embedding=[0.2]), SimpleNamespace(index=0, embedding=[0.1])],
        usage=SimpleNamespace(prompt_tokens=7),
    )
    result = real_embedder.embed(["a", "b"])
    assert result.vectors == [[0.1], [0.2]] and result.tokens == 7


def test_embedder_batches(real_embedder, monkeypatch):
    monkeypatch.setattr("src.embeddings.BATCH_SIZE", 2)
    real_embedder.client.embeddings.create.side_effect = lambda model, input: SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=[1.0]) for i in range(len(input))], usage=None
    )
    assert len(real_embedder.embed(["a", "b", "c"]).vectors) == 3
    assert real_embedder.client.embeddings.create.call_count == 2


@pytest.mark.parametrize(
    "error, message",
    [
        (openai.AuthenticationError("401", response=httpx.Response(401, request=REQUEST), body=None), "API key"),
        (openai.APIConnectionError(request=REQUEST), "conectar"),
    ],
)
def test_embedder_errors(real_embedder, error, message):
    real_embedder.client.embeddings.create.side_effect = error
    with pytest.raises(LLMError, match=message):
        real_embedder.embed(["a"])


def test_embedder_needs_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Embedder(api_key=None, model="x")


# --- Ingesta y CLI, con embeddings falsos ---

def test_ingest_builds_index(index, embedder):
    report = ingest_module.ingest("fixed", embedder)
    assert report["chunks"] >= 20 and report["dimensions"] == 512
    assert report["cost_usd"] is None  # modelo falso, sin precio


def run_cli(monkeypatch, capsys, embedder, provider, *args):
    monkeypatch.setattr(main_module, "Embedder", lambda key, model: embedder)
    monkeypatch.setattr(main_module, "build_provider", lambda name, settings: provider)
    monkeypatch.setattr("src.assistant.METRICS_PATH", None)
    monkeypatch.setattr(sys, "argv", ["main", *args])
    code = 0
    try:
        main_module.main()
    except SystemExit as exit_:
        code = exit_.code
    return code, capsys.readouterr()


def test_cli_prints_contract(index, embedder, monkeypatch, capsys):
    provider = FakeProvider(answer_json("15 días [hr_policies.md_0]", ["hr_policies.md_0"]))
    code, out = run_cli(monkeypatch, capsys, embedder, provider, "¿vacaciones?")
    assert code == 0
    assert set(json.loads(out.out)) == {"user_question", "system_answer", "chunks_related"}


def test_cli_failure_exits_1(index, embedder, monkeypatch, capsys):
    code, out = run_cli(monkeypatch, capsys, embedder, FakeProvider("x", "y"), "¿vacaciones?")
    assert code == 1 and "invalid_response" in out.err


def test_cli_warns_dropped_citation(index, embedder, monkeypatch, capsys):
    provider = FakeProvider(answer_json("x [it_manual.md_99]", ["it_manual.md_99"]))
    _, out = run_cli(monkeypatch, capsys, embedder, provider, "¿vacaciones?")
    assert "se descartaron citas" in out.err


def test_cli_without_index_exits_2(tmp_path, embedder, monkeypatch, capsys):
    monkeypatch.setattr("src.vector_store.CHROMA_DIR", tmp_path / "vacío")
    code, out = run_cli(monkeypatch, capsys, embedder, FakeProvider(), "hola")
    assert code == 2 and "ingest" in out.err


@pytest.mark.parametrize("value", ["0", "-3"])
def test_cli_rejects_non_positive_top_k(index, embedder, monkeypatch, capsys, value):
    code, out = run_cli(monkeypatch, capsys, embedder, FakeProvider(), "hola", "--top-k", value)
    assert code == 2 and "mayor o igual a 1" in out.err
