"""Extra credits: multi-query (QueryRewriter) y re-ranking (Reranker), con adaptadores falsos y reales simulados."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from evals.runner import run_extras
from src.domain.errors import LLMError
from src.infrastructure import cross_encoder_reranker
from src.infrastructure.cross_encoder_reranker import CrossEncoderReranker
from src.infrastructure.llm_query_rewriter import LLMQueryRewriter
from src.infrastructure.yaml_prompts import load_prompt
from src.domain.models import RewriteResult
from tests.conftest import FakeProvider


class FixedRewriter:
    def __init__(self, *variants):
        self.variants = list(variants)

    def rewrite(self, question):
        return RewriteResult(queries=[question, *self.variants], input_tokens=50, output_tokens=10)


class ReverseReranker:
    """Invierte el orden de los candidatos: deja claro si el retriever usa el reranker."""

    model = "reverse"

    def __init__(self):
        self.seen = []

    def rerank(self, query, candidates):
        self.seen.append(len(candidates))
        return [replace(item, score=float(n)) for n, item in enumerate(reversed(candidates))]


# --- Multi-query ---

def test_multi_query_fuses_variants_and_counts_tokens(container, monkeypatch):
    retriever = container.retriever("headings")
    retriever.rewriter = FixedRewriter("estipendio home office conectividad")
    results = retriever.search("plata internet casa", mode="lexical", top_k=3)
    assert results and results[0].chunk.section == "Modalidad de Trabajo y Home Office"
    assert retriever.rewrite_tokens == (50, 10)


def test_rewriter_parses_variants_and_keeps_original_first():
    reply = json.dumps({"queries": ["¿Cuál es el estipendio de home office?", "plata internet casa", "  "]})
    result = LLMQueryRewriter(FakeProvider(reply), load_prompt("rewrite")).rewrite("plata internet casa")
    assert result.queries == ["plata internet casa", "¿Cuál es el estipendio de home office?"]
    assert result.input_tokens == 100


@pytest.mark.parametrize("answer", ["no es json", LLMError("fake", "HTTP 500")])
def test_rewriter_failure_falls_back_to_original(answer):
    result = LLMQueryRewriter(FakeProvider(answer), load_prompt("rewrite")).rewrite("hola")
    assert result.queries == ["hola"]


def test_rewrite_tokens_are_added_to_the_answer_cost(container):
    from src.application.answer_question import AnswerQuestion
    from tests.conftest import answer_json

    retriever = container.retriever("headings")
    retriever.rewriter = FixedRewriter("vacaciones anticipación")
    result = AnswerQuestion(retriever, FakeProvider(answer_json("ok", [])), load_prompt("answer"))("vacas aviso")
    assert (result.input_tokens, result.output_tokens) == (150, 30)  # 100 + 50 del rewriter, 20 + 10


# --- Re-ranking ---

def test_reranker_gets_more_candidates_than_top_k(container):
    retriever = container.retriever("headings")
    reranker = ReverseReranker()
    retriever.reranker = reranker
    results = retriever.search("vacaciones", mode="hybrid", top_k=2)
    assert reranker.seen == [10]  # RERANK_CANDIDATES
    assert len(results) == 2 and results[0].score == 0.0


def test_cross_encoder_sorts_by_score(monkeypatch, retriever):
    class FakeCrossEncoder:
        def __init__(self, model):
            self.model = model

        def predict(self, pairs):
            return [len(content) for _, content in pairs]  # gana el chunk más largo

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    candidates = retriever.search("vacaciones", top_k=3)
    reranked = CrossEncoderReranker("fake").rerank("vacaciones", candidates)
    assert [len(i.chunk.content) for i in reranked] == sorted((len(i.chunk.content) for i in candidates), reverse=True)
    assert CrossEncoderReranker("fake").rerank("x", []) == []


def test_cross_encoder_without_optional_deps(monkeypatch):
    monkeypatch.setattr(cross_encoder_reranker, "deps_installed", lambda: True)
    reranker = CrossEncoderReranker("x")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # el import falla al cargar
    with pytest.raises(RuntimeError, match="requirements-rerank.txt"):
        reranker._load()


def test_missing_deps_fail_when_building_the_reranker(monkeypatch):
    monkeypatch.setattr(cross_encoder_reranker.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="requirements-rerank.txt"):
        CrossEncoderReranker("x")


def test_cli_rerank_without_deps_is_a_config_error(container, monkeypatch, capsys):
    from src.interfaces import cli

    monkeypatch.setattr(cross_encoder_reranker.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as exit_:
        cli.main(["hola", "--rerank"], container)
    assert exit_.value.code == 2
    assert "requirements-rerank.txt" in capsys.readouterr().err


def test_container_wires_extras(container, monkeypatch):
    monkeypatch.setattr(cross_encoder_reranker, "deps_installed", lambda: True)
    retriever = container.retriever("headings", rewrite=True, rerank=True)
    assert isinstance(retriever.rewriter, LLMQueryRewriter)
    assert isinstance(retriever.reranker, CrossEncoderReranker)
    assert container.reranker() is container.reranker()  # el modelo se carga una sola vez
    assert cross_encoder_reranker.DEFAULT_MODEL == container.settings.rerank_model


# --- Runner ---

def test_run_extras_compares_variants(container):
    base = container.retriever("headings")
    multi = container.retriever("headings")
    multi.rewriter = FixedRewriter("otra forma de preguntar")
    cases = [{"id": "x", "type": "badly_phrased", "question": "vacas aviso", "out_of_scope": False,
              "evidence": ["con al menos 15 días de anticipación"], "expected_chunks": {"headings": ["hr_policies.md_0"]}}]
    results = run_extras({"base": base, "multi_query": multi}, cases, top_k=4)
    assert set(results) == {"base", "multi_query"}
    assert results["multi_query"]["summary"]["rewrite_tokens"] == {"input": 50, "output": 10}
    assert results["base"]["summary"]["avg_latency_s"] >= 0
