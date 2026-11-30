"""Golden dataset, métricas de retrieval y generación, y el juez, sin APIs."""

import json

import pytest

from evals import runner
from evals.label import DATASET_PATH, label
from evals.questions import QUESTIONS
from evals.runner import judge, run_generation, run_retrieval, score_retrieval, summarize_generation
from src.application.answer_question import AnswerQuestion
from src.domain.models import Chunk, ScoredChunk
from src.infrastructure.yaml_prompts import load_prompt
from tests.conftest import FakeProvider, answer_json

CASE = {
    "id": "x", "type": "direct", "question": "¿Vacaciones?", "out_of_scope": False,
    "evidence": ["15 días de anticipación", "14 días corridos"],
    "expected_chunks": {"headings": ["a.md_0"]},
}


def scored(chunk_id: str, content: str) -> ScoredChunk:
    return ScoredChunk(Chunk(chunk_id, "a.md", "S", "headings", content), 0.5)


# --- Dataset ---

def test_dataset_file_matches_questions():
    """dataset.jsonl está al día con questions.py (si falla: python -m evals.label)."""
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()]
    assert rows == label()


def test_dataset_size_and_types():
    types = [q[1] for q in QUESTIONS]
    assert len(QUESTIONS) >= 25
    assert {"synonym", "cross_doc", "distractor", "out_of_scope"} <= set(types)
    assert len({q[0] for q in QUESTIONS}) == len(QUESTIONS)


def test_label_rejects_evidence_not_in_corpus():
    with pytest.raises(ValueError, match="no está en el corpus"):
        label([("z", "direct", "¿?", ["frase inventada"])])


def test_label_rejects_evidence_split_between_chunks():
    corpus = {"a.md": "# A\n## Uno\nprimera parte\n## Dos\nsegunda parte"}
    with pytest.raises(ValueError, match="ningún chunk"):
        label([("z", "direct", "¿?", ["primera parte\n## Dos"])], corpus)


# --- Retrieval ---

def test_score_retrieval_metrics():
    ranking = [scored("b.md_0", "nada"), scored("a.md_0", "15 días de anticipación"), scored("c.md_0", "x")]
    row = score_retrieval(CASE, "headings", ranking, top_k=2)
    assert row["precision"] == 0.5
    assert row["recall"] == 0.5  # 1 de las 2 frases de evidencia
    assert row["hit"] is True
    assert row["reciprocal_rank"] == 0.5


def test_score_retrieval_miss():
    row = score_retrieval(CASE, "headings", [scored("b.md_0", "nada")], top_k=1)
    assert (row["precision"], row["recall"], row["hit"], row["reciprocal_rank"]) == (0, 0, False, 0)


def test_run_retrieval_on_fake_index(retriever):
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()]
    results = run_retrieval(retriever, cases, top_k=4)
    assert {"vector", "lexical", "hybrid_w1", "hybrid_w0.5"} <= set(results)
    summary = results["hybrid_w1"]["summary"]
    assert summary["n"] == sum(not case["out_of_scope"] for case in cases)
    assert 0 <= summary["recall"] <= 1 and "synonym" in summary["by_type"]


# --- Generación ---

def test_judge_parses_verdict():
    provider = FakeProvider(json.dumps({"verdict": "partial", "unsupported_claims": ["x"], "reason": "r"}))
    verdict, tokens_in, _ = judge(CASE, "respuesta", [], provider, load_prompt("judge"))
    assert verdict["verdict"] == "partial"
    assert tokens_in == 100
    assert "(ninguno)" in provider.calls[0]["user"]


def test_judge_retries_then_reports_error():
    provider = FakeProvider("no sé", "")
    verdict, tokens_in, _ = judge(CASE, "r", [], provider, load_prompt("judge"))
    assert verdict["verdict"] is None and verdict["judge_error"]
    assert len(provider.calls) == 2 and tokens_in == 200


def test_judge_recovers_on_second_attempt():
    ok = json.dumps({"verdict": "grounded", "unsupported_claims": [], "reason": "r"})
    verdict, _, _ = judge(CASE, "r", [], FakeProvider("{cortado", ok), load_prompt("judge"))
    assert verdict["verdict"] == "grounded"


def test_run_generation_and_summary(retriever):
    answerable = {**CASE, "expected_chunks": {"headings": ["hr_policies.md_0"]}}
    out_of_scope = {**CASE, "id": "o", "out_of_scope": True, "expected_chunks": {"headings": []}}
    prompt = load_prompt("answer")
    provider = FakeProvider(answer_json("15 días [hr_policies.md_0]", ["hr_policies.md_0"]), answer_json(prompt.refusal, []))
    judge_provider = FakeProvider(json.dumps({"verdict": "grounded", "unsupported_claims": [], "reason": "ok"}))
    answer = AnswerQuestion(retriever, provider, prompt)
    result = run_generation(answer, [answerable, out_of_scope], judge_provider, load_prompt("judge"), 4, 0)
    summary = result["summary"]
    assert summary["groundedness"] == 1.0
    assert summary["correct_refusals"] == 1 and summary["false_refusals"] == 0
    assert summary["cites_expected_rate"] == 1.0
    assert len(judge_provider.calls) == 1  # el rechazo no se juzga


def test_summarize_generation_counts_false_refusals():
    rows = [
        {"out_of_scope": False, "status": "no_answer", "cites_expected": False, "latency_s": 1},
        {"out_of_scope": False, "status": "ok", "cites_expected": True, "latency_s": 1, "judge": {"verdict": "partial"}},
        {"out_of_scope": True, "status": "ok", "cites_expected": False, "latency_s": 1},
        {"out_of_scope": False, "status": "ok", "cites_expected": True, "latency_s": 1, "judge": {"verdict": None, "judge_error": True}},
    ]
    summary = summarize_generation(rows, [0.1, 0.2, 0.3, 0.0])
    assert summary["false_refusals"] == 1
    assert summary["correct_refusals"] == 0
    assert summary["groundedness"] == 0.5  # el error del juez no entra en el promedio
    assert summary["judge_errors"] == 1
    assert summary["cost_usd"] == pytest.approx(0.6)


def test_pct():
    assert runner.pct(None) == "-" and runner.pct(0.5) == "50.0%"


def test_retrieval_depth_covers_large_top_k(retriever):
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()][:2]
    row = run_retrieval(retriever, cases, top_k=12)["vector"]["cases"][0]
    assert len(row["retrieved"]) == 12
