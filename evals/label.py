"""Genera evals/dataset.jsonl a partir de evals/questions.py.

Uso:
    python -m evals.label

Para cada pregunta y cada estrategia, un chunk es esperado si contiene alguna frase de evidencia.
Falla si una frase no aparece completa en ningún chunk de alguna estrategia: en ese caso la
pregunta no se podría responder con ese chunking y hay que revisar la frase.
"""

import json
from pathlib import Path

from evals.questions import QUESTIONS
from ingest.chunking import STRATEGIES, build_chunks
from src.infrastructure.corpus_files import load_corpus

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"


def label(questions=QUESTIONS, corpus: dict[str, str] | None = None) -> list[dict]:
    corpus = corpus if corpus is not None else load_corpus()
    corpus_text = "\n".join(corpus.values())
    chunks = {strategy: build_chunks(strategy, corpus) for strategy in STRATEGIES}
    rows = []
    for qid, qtype, question, evidence in questions:
        expected = {}
        for phrase in evidence:
            if phrase not in corpus_text:
                raise ValueError(f"{qid}: la evidencia no está en el corpus: {phrase!r}")
        for strategy, items in chunks.items():
            ids = []
            for phrase in evidence:
                matching = [chunk.chunk_id for chunk in items if phrase in chunk.content]
                if not matching:
                    raise ValueError(f"{qid}: ningún chunk de '{strategy}' contiene completa la frase {phrase!r}")
                ids.extend(chunk_id for chunk_id in matching if chunk_id not in ids)
            expected[strategy] = ids
        rows.append({
            "id": qid,
            "type": qtype,
            "question": question,
            "evidence": evidence,
            "expected_chunks": expected,
            "out_of_scope": qtype == "out_of_scope",
        })
    return rows


def main() -> None:
    rows = label()
    DATASET_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} preguntas escritas en {DATASET_PATH.name}")
    for row in rows:
        print(f"{row['id']} {row['type']:<12} " + "  ".join(f"{s}={row['expected_chunks'][s]}" for s in STRATEGIES))


if __name__ == "__main__":
    main()
