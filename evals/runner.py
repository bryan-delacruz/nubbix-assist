"""Suite de evals: mide retrieval y generación por separado, para cada estrategia de chunking.

Uso:
    python -m evals.runner                                  # las 2 estrategias, retrieval + generación
    python -m evals.runner --retrieval-only                 # solo retrieval: cuesta casi $0
    python -m evals.runner --strategy headings --judge-provider anthropic

1. Retrieval (sin LLM, solo embeddings), con el mismo dataset y el mismo top_k para todo:
   para cada estrategia y cada modo de búsqueda (vector, lexical, hybrid), sobre las preguntas
   que tienen respuesta en el corpus:
   - precision@k: de los k chunks recuperados, qué fracción es esperada.
   - recall@k: qué fracción de la evidencia necesaria está en los k chunks. Se cuenta por frase
     de evidencia, no por chunk: con fixed una frase puede estar repetida en 2 chunks por el
     solapamiento, y recuperar uno solo ya alcanza.
   - hit rate@k: en qué fracción de preguntas aparece al menos un chunk esperado.
   - MRR: 1 / posición del primer chunk esperado (0 si no aparece en el top 10).
2. Generación (con LLM), con búsqueda híbrida:
   - groundedness: un LLM juez (prompts/judge.yaml) decide si cada respuesta se sostiene en
     los chunks que cita: grounded = 1, partial = 0,5, not_grounded = 0.
   - citas: fracción de respuestas que citan al menos un chunk esperado.
   - rechazo honesto (bonus): fuera de alcance rechazadas / total fuera de alcance, y rechazos
     indebidos en preguntas que sí tienen respuesta.

Guarda el detalle en evals/results/<estrategia>.json y un resumen en evals/results/summary.json.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ValidationError
from typing import Literal

from ingest.chunking import STRATEGIES
from src.assistant import ask, build_context, extract_json
from src.config import SUPPORTED_PROVIDERS, load_settings
from src.embeddings import Embedder
from src.pricing import estimate_cost
from src.prompts import Prompt, load_prompt
from src.providers.base import LLMError, LLMProvider
from src.providers.factory import build_provider
from src.retriever import DEFAULT_TOP_K, MODES, Retriever

EVALS_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALS_DIR / "dataset.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
MRR_DEPTH = 10
# Pesos del ranking léxico que se comparan en el modo híbrido (el vectorial pesa 1).
LEXICAL_WEIGHTS = (1.0, 0.5, 0.25)
VERDICT_SCORE = {"grounded": 1.0, "partial": 0.5, "not_grounded": 0.0}


class Verdict(BaseModel):
    verdict: Literal["grounded", "partial", "not_grounded"]
    unsupported_claims: list[str]
    reason: str


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


# --- Retrieval ---

def retrieval_row(case: dict, strategy: str, ranking: list) -> tuple[dict, dict]:
    """Métricas de una pregunta. ranking = chunks recuperados en orden (hasta MRR_DEPTH)."""
    expected = set(case["expected_chunks"][strategy])
    ids = [item.chunk.chunk_id for item in ranking]
    return ids, expected


def score_retrieval(case: dict, strategy: str, ranking: list, top_k: int) -> dict:
    expected = set(case["expected_chunks"][strategy])
    ids = [item.chunk.chunk_id for item in ranking]
    top = ranking[:top_k]
    relevant_in_top = [item.chunk.chunk_id for item in top if item.chunk.chunk_id in expected]
    covered = [phrase for phrase in case["evidence"] if any(phrase in item.chunk.content for item in top)]
    first = next((position for position, chunk_id in enumerate(ids, start=1) if chunk_id in expected), None)
    return {
        "id": case["id"],
        "type": case["type"],
        "retrieved": ids[:top_k],
        "expected": sorted(expected),
        "precision": len(relevant_in_top) / top_k,
        "recall": len(covered) / len(case["evidence"]),
        "hit": bool(relevant_in_top),
        "reciprocal_rank": 1 / first if first else 0.0,
    }


def summarize_retrieval(rows: list[dict]) -> dict:
    by_type: dict[str, list[dict]] = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row)

    def metrics(items: list[dict]) -> dict:
        return {
            "n": len(items),
            "precision": mean([row["precision"] for row in items]),
            "recall": mean([row["recall"] for row in items]),
            "hit_rate": mean([float(row["hit"]) for row in items]),
            "mrr": mean([row["reciprocal_rank"] for row in items]),
        }

    return {**metrics(rows), "by_type": {name: metrics(items) for name, items in sorted(by_type.items())}}


def run_retrieval(retriever: Retriever, cases: list[dict], top_k: int) -> dict:
    answerable = [case for case in cases if not case["out_of_scope"]]
    variants = [("vector", "vector", 1.0), ("lexical", "lexical", 1.0)] + [
        (f"hybrid_w{weight:g}", "hybrid", weight) for weight in LEXICAL_WEIGHTS
    ]
    results = {}
    for name, mode, weight in variants:
        rows = [
            score_retrieval(case, retriever.strategy, retriever.search(case["question"], mode, MRR_DEPTH, lexical_weight=weight), top_k)
            for case in answerable
        ]
        results[name] = {"summary": summarize_retrieval(rows), "cases": rows}
    return results


# --- Generación ---

def judge(case: dict, answer: str, cited: list, provider: LLMProvider, prompt: Prompt, attempts: int = 2) -> tuple[dict, int, int]:
    """Devuelve (veredicto, tokens de entrada, tokens de salida).

    Si el juez no devuelve un JSON válido después de `attempts` intentos, el veredicto es None con
    judge_error: ese caso queda fuera del promedio de groundedness (es una falla del juez, no del
    asistente) y se reporta aparte.
    """
    user = prompt.user.format(question=case["question"], answer=answer, context=build_context(cited) or "(ninguno)")
    tokens_in = tokens_out = 0
    text = ""
    for _ in range(attempts):
        reply = provider.complete(prompt.system, user, prompt.max_tokens)
        tokens_in += reply.input_tokens
        tokens_out += reply.output_tokens
        text = reply.text
        try:
            return Verdict.model_validate_json(extract_json(text)).model_dump(), tokens_in, tokens_out
        except ValidationError:
            continue
    return {"verdict": None, "unsupported_claims": [], "reason": f"Respuesta del juez inválida: {text[:200]}", "judge_error": True}, tokens_in, tokens_out


def run_generation(retriever, cases, provider, answer_prompt, judge_provider, judge_prompt, top_k, delay) -> dict:
    rows, costs = [], []
    for number, case in enumerate(cases, start=1):
        if number > 1 and delay:
            time.sleep(delay)
        result = ask(case["question"], retriever, provider, answer_prompt, mode="hybrid", top_k=top_k, metrics_path=None)
        cited = [item for item in result.retrieved if item.chunk.chunk_id in {ref.chunk_id for ref in result.response.chunks_related}]
        expected = set(case["expected_chunks"][retriever.strategy])
        row = {
            "id": case["id"],
            "type": case["type"],
            "out_of_scope": case["out_of_scope"],
            "status": result.status,
            "answer": result.response.system_answer,
            "cited": [ref.chunk_id for ref in result.response.chunks_related],
            "cites_expected": bool(expected & {ref.chunk_id for ref in result.response.chunks_related}),
            "dropped_citations": result.dropped_citations,
            "latency_s": round(result.latency_s, 3),
        }
        cost = (estimate_cost(provider.model, result.input_tokens, result.output_tokens) or 0) + \
            (estimate_cost(retriever.embedder.model, result.embedding_tokens, 0) or 0)
        if result.status == "ok":
            try:
                verdict, judge_in, judge_out = judge(case, result.response.system_answer, cited, judge_provider, judge_prompt)
                cost += estimate_cost(judge_provider.model, judge_in, judge_out) or 0
            except LLMError as error:
                verdict = {"verdict": None, "unsupported_claims": [], "reason": str(error), "judge_error": True}
            row["judge"] = verdict
        costs.append(cost)
        rows.append(row)
        label = row.get("judge", {}).get("verdict") or row["status"]
        print(f"  [{retriever.strategy} {number}/{len(cases)}] {case['id']}: {label}", file=sys.stderr)
    return {"summary": summarize_generation(rows, costs), "cases": rows}


def summarize_generation(rows: list[dict], costs: list[float]) -> dict:
    answerable = [row for row in rows if not row["out_of_scope"]]
    out_of_scope = [row for row in rows if row["out_of_scope"]]
    judged = [row for row in answerable if row.get("judge", {}).get("verdict")]
    return {
        "answered": sum(row["status"] == "ok" for row in answerable),
        "answerable": len(answerable),
        "groundedness": mean([VERDICT_SCORE[row["judge"]["verdict"]] for row in judged]),
        "fully_grounded_rate": mean([float(row["judge"]["verdict"] == "grounded") for row in judged]),
        "judged": len(judged),
        "judge_errors": sum(bool(row.get("judge", {}).get("judge_error")) for row in rows),
        "cites_expected_rate": mean([float(row["cites_expected"]) for row in answerable if row["status"] == "ok"]),
        "correct_refusals": sum(row["status"] == "no_answer" for row in out_of_scope),
        "out_of_scope": len(out_of_scope),
        "false_refusals": sum(row["status"] == "no_answer" for row in answerable),
        "errors": sum(row["status"] not in ("ok", "no_answer") for row in rows),
        "avg_latency_s": mean([row["latency_s"] for row in rows]),
        "cost_usd": round(sum(costs), 6),
    }


# --- Reporte ---

def pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def print_retrieval(results: dict, top_k: int) -> None:
    print(f"\n=== Retrieval (top_k={top_k}, {next(iter(next(iter(results.values())).values()))['summary']['n']} preguntas con respuesta) ===\n")
    print(f"{'estrategia':<10} {'modo':<15} {'precision':>9} {'recall':>8} {'hit rate':>9} {'MRR':>7}")
    for strategy, modes in results.items():
        for mode, data in modes.items():
            s = data["summary"]
            print(f"{strategy:<10} {mode:<15} {pct(s['precision']):>9} {pct(s['recall']):>8} {pct(s['hit_rate']):>9} {s['mrr']:>7.3f}")
    print("\nRecall por tipo de pregunta (vector / lexical / hybrid con peso léxico 1):")
    types = next(iter(results.values()))["vector"]["summary"]["by_type"]
    print(f"{'tipo':<14}" + "".join(f"{strategy:>26}" for strategy in results))
    for name in types:
        cells = []
        for s in results:
            values = [results[s][m]["summary"]["by_type"][name]["recall"] for m in ("vector", "lexical", "hybrid_w1")]
            cells.append(" / ".join(pct(v) for v in values))
        print(f"{name:<14}" + "".join(f"{cell:>26}" for cell in cells))


def print_generation(results: dict) -> None:
    print("\n=== Generación (búsqueda híbrida) ===\n")
    print(f"{'estrategia':<10} {'groundedness':>12} {'100% fundadas':>14} {'cita esperado':>14} {'rechazo OK':>11} {'rechazo indebido':>17} {'errores juez':>13} {'costo':>9}")
    for strategy, data in results.items():
        s = data["summary"]
        refusals = f"{s['correct_refusals']}/{s['out_of_scope']}"
        false_refusals = f"{s['false_refusals']}/{s['answerable']}"
        print(
            f"{strategy:<10} {pct(s['groundedness']):>12} {pct(s['fully_grounded_rate']):>14} {pct(s['cites_expected_rate']):>14} "
            f"{refusals:>11} {false_refusals:>17} {s['judge_errors']:>13} {'$' + format(s['cost_usd'], '.4f'):>9}"
        )


def parse_args(default_provider: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evals de retrieval y generación por estrategia de chunking.")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--retrieval-only", action="store_true", help="No llama al LLM: solo métricas de retrieval")
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=default_provider, help="LLM que responde")
    parser.add_argument("--judge-provider", choices=SUPPORTED_PROVIDERS, default=default_provider, help="LLM juez de groundedness")
    parser.add_argument("--delay", type=float, default=0.0, help="Segundos entre preguntas (capa gratuita de Gemini)")
    return parser.parse_args()


def main() -> None:
    settings = load_settings()
    args = parse_args(settings.default_provider)
    cases = load_dataset()
    embedder = Embedder(settings.openai_api_key, settings.embedding_model)
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    retrievers = {strategy: Retriever(strategy, embedder) for strategy in strategies}

    retrieval = {strategy: run_retrieval(retriever, cases, args.top_k) for strategy, retriever in retrievers.items()}
    print_retrieval(retrieval, args.top_k)

    generation = {}
    if not args.retrieval_only:
        provider = build_provider(args.provider, settings)
        judge_provider = build_provider(args.judge_provider, settings)
        answer_prompt, judge_prompt = load_prompt("answer"), load_prompt("judge")
        print("\nGenerando respuestas y juzgando groundedness...", file=sys.stderr)
        for strategy, retriever in retrievers.items():
            generation[strategy] = run_generation(retriever, cases, provider, answer_prompt, judge_provider, judge_prompt, args.top_k, args.delay)
        print_generation(generation)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_k": args.top_k,
        "embedding_model": embedder.model,
        "dataset_size": len(cases),
    }
    if generation:
        meta.update({
            "provider": args.provider, "model": build_provider(args.provider, settings).model,
            "judge_provider": args.judge_provider, "judge_model": build_provider(args.judge_provider, settings).model,
            "answer_prompt": load_prompt("answer").version, "judge_prompt": load_prompt("judge").version,
        })
    for strategy in strategies:
        detail = {**meta, "strategy": strategy, "retrieval": retrieval[strategy], "generation": generation.get(strategy)}
        (RESULTS_DIR / f"{strategy}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        **meta,
        "retrieval": {s: {m: d["summary"] for m, d in modes.items()} for s, modes in retrieval.items()},
        "generation": {s: d["summary"] for s, d in generation.items()},
    }
    summary_path = RESULTS_DIR / ("summary.json" if args.strategy == "all" else f"summary_{args.strategy}.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetalle guardado en evals/results/")


if __name__ == "__main__":
    main()
