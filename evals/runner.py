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

3. Extra credits (--extras): con la estrategia elegida y búsqueda híbrida, compara el retrieval
   base contra multi-query (reformulación con LLM), re-ranking con cross-encoder y ambos juntos:
   mismas métricas, más la latencia media de la búsqueda y el costo de la reformulación.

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
from src.application.answer_question import AnswerQuestion
from src.application.retrieval import DEFAULT_TOP_K, HybridRetriever
from src.domain.errors import LLMError
from src.domain.models import Prompt
from src.domain.ports import LLMProvider
from src.domain.rules import build_context, extract_json
from src.infrastructure.config import SUPPORTED_PROVIDERS
from src.infrastructure.pricing import estimate_cost
from src.interfaces.container import Container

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


def run_retrieval(retriever: HybridRetriever, cases: list[dict], top_k: int) -> dict:
    answerable = [case for case in cases if not case["out_of_scope"]]
    variants = [("vector", "vector", 1.0), ("lexical", "lexical", 1.0)] + [
        (f"hybrid_w{weight:g}", "hybrid", weight) for weight in LEXICAL_WEIGHTS
    ]
    results = {}
    for name, mode, weight in variants:
        rows = [
            score_retrieval(case, retriever.strategy, retriever.search(case["question"], mode, max(top_k, MRR_DEPTH), lexical_weight=weight), top_k)
            for case in answerable
        ]
        results[name] = {"summary": summarize_retrieval(rows), "cases": rows}
    return results


# --- Extra credits: multi-query y re-ranking ---

EXTRA_VARIANTS = (("base", False, False), ("multi_query", True, False), ("rerank", False, True), ("multi_query+rerank", True, True))


def run_extras(retrievers: dict[str, HybridRetriever], cases: list[dict], top_k: int) -> dict:
    """retrievers: un retriever ya armado por variante (mismo índice y misma estrategia)."""
    answerable = [case for case in cases if not case["out_of_scope"]]
    results = {}
    for name, retriever in retrievers.items():
        rows, latencies = [], []
        for case in answerable:
            started = time.perf_counter()
            ranking = retriever.search(case["question"], "hybrid", max(top_k, MRR_DEPTH))
            latencies.append(time.perf_counter() - started)
            rows.append(score_retrieval(case, retriever.strategy, ranking, top_k))
        tokens_in, tokens_out = retriever.rewrite_tokens
        summary = summarize_retrieval(rows)
        summary["avg_latency_s"] = mean(latencies)
        summary["rewrite_tokens"] = {"input": tokens_in, "output": tokens_out}
        results[name] = {"summary": summary, "cases": rows}
        print(f"  [extras] {name}: listo", file=sys.stderr)
    return results


def print_extras(results: dict, strategy: str, top_k: int) -> None:
    print(f"\n=== Extra credits ({strategy}, híbrida, top_k={top_k}) ===\n")
    print(f"{'variante':<20} {'precision':>9} {'recall':>8} {'hit rate':>9} {'MRR':>7} {'mal formuladas (MRR)':>21} {'latencia':>9}")
    for name, data in results.items():
        s = data["summary"]
        bad = s["by_type"].get("badly_phrased", {}).get("mrr")
        print(f"{name:<20} {pct(s['precision']):>9} {pct(s['recall']):>8} {pct(s['hit_rate']):>9} {s['mrr']:>7.3f} "
              f"{('-' if bad is None else format(bad, '.3f')):>21} {s['avg_latency_s']:>8.2f}s")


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


def run_generation(answer: AnswerQuestion, cases: list[dict], judge_provider: LLMProvider, judge_prompt: Prompt, top_k: int, delay: float) -> dict:
    """Responde cada pregunta con el caso de uso (sin registrar métricas) y juzga su groundedness."""
    retriever, provider = answer.retriever, answer.llm
    rows, costs = [], []
    for number, case in enumerate(cases, start=1):
        if number > 1 and delay:
            time.sleep(delay)
        result = answer(case["question"], mode="hybrid", top_k=top_k)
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


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser un entero mayor o igual a 1")
    return number


def parse_args(default_provider: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evals de retrieval y generación por estrategia de chunking.")
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    parser.add_argument("--top-k", type=positive_int, default=DEFAULT_TOP_K)
    parser.add_argument("--retrieval-only", action="store_true", help="No llama al LLM: solo métricas de retrieval")
    parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=default_provider, help="LLM que responde")
    parser.add_argument("--judge-provider", choices=SUPPORTED_PROVIDERS, default=default_provider, help="LLM juez de groundedness")
    parser.add_argument("--delay", type=float, default=0.0, help="Segundos entre preguntas (capa gratuita de Gemini)")
    parser.add_argument("--extras", action="store_true", help="Solo extra credits: compara multi-query y re-ranking contra la búsqueda base")
    parser.add_argument("--extras-strategy", choices=STRATEGIES, default="headings")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, container: Container | None = None) -> None:
    container = container or Container()
    args = parse_args(container.settings.default_provider, argv)
    cases = load_dataset()
    if args.extras:
        retrievers = {
            name: container.retriever(args.extras_strategy, rewrite=rewrite, rerank=rerank, provider=args.provider)
            for name, rewrite, rerank in EXTRA_VARIANTS
        }
        extras = run_extras(retrievers, cases, args.top_k)
        print_extras(extras, args.extras_strategy, args.top_k)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        report = {
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "strategy": args.extras_strategy,
            "top_k": args.top_k, "rewrite_model": container.llm(args.provider).model,
            "rerank_model": container.settings.rerank_model, "variants": extras,
        }
        (RESULTS_DIR / f"extras_{args.extras_strategy}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nDetalle guardado en evals/results/")
        return
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    retrievers = {strategy: container.retriever(strategy) for strategy in strategies}

    retrieval = {strategy: run_retrieval(retriever, cases, args.top_k) for strategy, retriever in retrievers.items()}
    print_retrieval(retrieval, args.top_k)

    generation = {}
    provider = judge_provider = None
    if not args.retrieval_only:
        provider = container.llm(args.provider)
        judge_provider = container.llm(args.judge_provider)
        answer_prompt, judge_prompt = container.prompts.load("answer"), container.prompts.load("judge")
        print("\nGenerando respuestas y juzgando groundedness...", file=sys.stderr)
        for strategy, retriever in retrievers.items():
            answer = AnswerQuestion(retriever, provider, answer_prompt)  # sin métricas: los evals no son tráfico real
            generation[strategy] = run_generation(answer, cases, judge_provider, judge_prompt, args.top_k, args.delay)
        print_generation(generation)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_k": args.top_k,
        "embedding_model": container.embedder().model,
        "dataset_size": len(cases),
    }
    if generation:
        meta.update({
            "provider": args.provider, "model": provider.model,
            "judge_provider": args.judge_provider, "judge_model": judge_provider.model,
            "answer_prompt": container.prompts.load("answer").version, "judge_prompt": container.prompts.load("judge").version,
        })
    # Una corrida solo de retrieval guarda en archivos aparte para no borrar los resultados de generación.
    suffix = "_retrieval" if args.retrieval_only else ""
    for strategy in strategies:
        detail = {**meta, "strategy": strategy, "retrieval": retrieval[strategy], "generation": generation.get(strategy)}
        (RESULTS_DIR / f"{strategy}{suffix}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        **meta,
        "retrieval": {s: {m: d["summary"] for m, d in modes.items()} for s, modes in retrieval.items()},
        "generation": {s: d["summary"] for s, d in generation.items()},
    }
    summary_path = RESULTS_DIR / (f"summary{suffix}.json" if args.strategy == "all" else f"summary_{args.strategy}{suffix}.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetalle guardado en evals/results/")


if __name__ == "__main__":
    main()
