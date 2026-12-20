# Nubbix Assist

[![CI](https://github.com/bryan-delacruz/nubbix-assist/actions/workflows/ci.yml/badge.svg)](https://github.com/bryan-delacruz/nubbix-assist/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Hybrid_BM25_%2B_Vector-10B981?style=flat-square)
![Chroma](https://img.shields.io/badge/Chroma-Vector_DB-FF6F00?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)

[🇪🇸 Leer en español](./README.es.md)

An internal knowledge **RAG assistant** that answers employee questions across HR policies, IT manuals, and Finance processes strictly from official documentation—with **inline source citations**, deterministic **out-of-scope refusal**, **hybrid search (BM25 + vector RRF)**, optional **multi-query rewriting** and **cross-encoder re-ranking**, a **Streamlit UI** with clickable citations, and separated retrieval + generation evaluations.

Part of the **Nubbix AI Suite**, alongside [Nubbix Triage](https://github.com/bryan-delacruz/nubbix-triage) (structured LLM ticket classification) and [Nubbix Desk](https://github.com/bryan-delacruz/nubbix-desk) (multi-agent LangGraph + MCP help desk).

| Recall@4 | Groundedness | Out-of-scope refusal | Cost per query | Automated tests |
| --- | --- | --- | --- | --- |
| **96.8%** (**100%** w/ multi-query) | **98.9%** (LLM judge: Claude Haiku) | **5/5** | ~\$0.0002 | **147** offline (86% cov) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (per chunking strategy)"]
        C[(data/corpus/*.md)] --> K[Chunking<br/>headings or fixed] --> E[Embeddings<br/>text-embedding-3-small] --> DB[(Chroma<br/>one collection per strategy)]
    end
    subgraph Query["Query pipeline"]
        Q[Question] --> V[Vector search<br/>cosine]
        Q --> L[Lexical search<br/>BM25]
        V --> F[RRF Fusion]
        L --> F
        F --> T[Top-4 chunks] --> G[LLM<br/>gpt-6-luna] --> J[JSON + inline citations]
    end
    DB -.-> V
    DB -.-> L
```

Built with Clean Architecture inside `src/` (`domain`, `application`, `infrastructure`, `interfaces`)—see [docs/architecture.md](./docs/architecture.md) for ports, adapters, and SOLID boundaries.

---

## Quick start

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/) (or `pip`), and an OpenAI API key (used for embeddings, answer generation, and query rewriting; an Anthropic key is optional for the cross-family evaluation judge).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env    # set OPENAI_API_KEY (and optional ANTHROPIC_API_KEY for eval judge)
```

### 1. Index the corpus
Build indices from scratch for both chunking strategies (~\$0.0001 total):

```bash
python -m ingest.ingest --strategy headings
python -m ingest.ingest --strategy fixed
```

### 2. Ask questions (CLI)

```bash
python -m src.main "¿Cuántos días me corresponden por casamiento?"
```

```json
{
  "user_question": "¿Cuántos días me corresponden por casamiento?",
  "system_answer": "Te corresponden 10 días corridos por matrimonio [hr_policies.md_0].",
  "chunks_related": [
    {
      "chunk_id": "hr_policies.md_0",
      "source": "hr_policies.md",
      "section": "Licencias y Vacaciones",
      "content": "# Políticas de Recursos Humanos - Nubbix\n## Licencias y Vacaciones\n[...]\n- Matrimonio: 10 días corridos.\n[...]",
      "score": 0.0246
    }
  ]
}
```

CLI options: `--strategy headings|fixed`, `--mode hybrid|vector|lexical`, `--top-k N` (default `4`), `--provider openai|gemini|anthropic`, `--rewrite`, and `--rerank`. `stdout` emits pure JSON while every query appends tokens, latency, and cost to `data/metrics.jsonl`.

### 3. Interactive UI & retrieval enhancements

| Capability | Command |
| --- | --- |
| **Streamlit UI** with clickable `[chunk_id]` citations & highlighted source fragments | `streamlit run src/interfaces/streamlit_app.py` |
| **Multi-query rewriting** (for terse or underspecified queries) | `python -m src.main "plata internet casa" --rewrite` |
| **Cross-encoder re-ranking** (`mmarco-mMiniLMv2-L12-H384-v1` on CPU) | `uv pip install -r requirements-rerank.txt && python -m src.main "plata internet casa" --rerank` |
| **Full retrieval ablation benchmark** | `python -m evals.runner --extras` |

### 4. Evaluate & test

```bash
python -m evals.runner --judge-provider anthropic   # retrieval + generation across both strategies (~$0.03)
python -m evals.runner --retrieval-only             # retrieval metrics only
python -m pytest --cov                              # 147 offline unit & integration tests (no APIs)
```

---

## Chunking & hybrid retrieval experiments

### Chunking comparison (`headings` vs. `fixed`)

| Strategy | Rule | Chunks | Precision@4 | Recall@4 | Hit rate@4 | MRR | Groundedness | False refusals |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`headings`** *(chosen)* | One chunk per `##` section with doc title | 18 | 27.7% | **96.8%** | **97.9%** | **0.878** | **98.9%** | **1/47** |
| `fixed` | 400-char windows, 100-char overlap on word boundaries | 27 | 30.3% | 92.5% | 93.6% | 0.833 | 97.7% | 3/47 |

**Why `headings` won:** Higher evidence recall, stronger ranking (MRR), and fewer false refusals. Fixed windows split policy rules across chunk boundaries, starving the generator of half a rule. `fixed` has slightly higher raw precision only because overlap duplicates sentences across two adjacent chunks.

### Hybrid search with Reciprocal Rank Fusion (RRF)

```text
score(chunk) = 1 / (60 + vector_rank) + 0.5 / (60 + lexical_rank)
```

- **Rank fusion (`k = 60`):** Combines rankings rather than raw scores since cosine similarity `[0, 1]` and unbounded BM25 scores are not directly comparable.
- **Lexical weight `0.5`:** Tuned across `{1.0, 0.5, 0.25}` for best MRR without losing recall.
- **Complementary strengths:** Accent-normalized BM25 catches exact tokens like `#nubbix-family` or `25,000`, while dense embeddings rescue paraphrases like *"café con wifi abierto"* → *"Wi-Fi pública"*.
- **Honest benchmark note:** On this compact 18-section corpus, pure vector search edges out hybrid slightly (97.9% recall), selectable via `--mode vector`. Hybrid remains default to protect exact identifier matching as the corpus scales.

---

## Stage-by-stage evaluation results

**Golden dataset:** [`evals/dataset.jsonl`](./evals/dataset.jsonl) contains **52 labeled queries** spanning direct lookups, synonyms, exact identifiers, close distractors, cross-document rules, multi-part questions, poorly phrased queries, and 5 out-of-scope questions.

- **Retrieval metrics:** Precision@4, Recall@4, Hit rate@4, and MRR evaluated deterministically per chunking strategy.
- **Generation groundedness:** Scored by a cross-family LLM judge ([`prompts/judge.yaml`](./prompts/judge.yaml), Claude Haiku) checking whether every claim is supported by its cited chunks: **98.9% groundedness** and **100%** of answers citing at least one expected chunk.
- **Out-of-scope refusal:** **5/5** out-of-scope queries are refused with a fixed phrase and empty `chunks_related`; partially answerable queries answer the supported part while declining the unsupported part.

### Multi-query rewriting & cross-encoder re-ranking ablation (`headings`, hybrid, `top_k = 4`)

| Variant | Recall@4 | MRR | MRR (8 poorly phrased queries) | Search latency |
| --- | :---: | :---: | :---: | :---: |
| Base hybrid | 96.8% | 0.878 | 0.719 | 0.39s |
| **Multi-query rewriting** | **100%** | **0.973** | **0.906** | 2.76s |
| Cross-encoder re-ranking | 95.7% | 0.925 | 0.646 | 1.02s |
| Both combined | 97.9% | 0.930 | 0.674 | 2.90s |

Multi-query rewriting delivers the largest gain (at ~\$0.00005/query), especially on terse queries. Cross-encoder re-ranking improves well-formed queries but degrades telegraphic ones because it scores against the raw query string; both stay opt-in flags. See [docs/evals.md](./docs/evals.md) for per-category breakdowns.

---

## Technical choices & known limitations

| Decision | Choice | Rationale |
| --- | --- | --- |
| Embeddings | `text-embedding-3-small` (1536d) | Multilingual, \$0.02/1M tokens; enforces index/query model parity at runtime |
| Vector store | Persistent Chroma (`data/chroma/`, cosine) | Local, zero-server setup with isolated collections per chunking strategy |
| Hybrid retrieval | BM25 (`rank-bm25`) + vector via RRF (`k=60`, `w_lex=0.5`) | Protects exact identifiers while preserving semantic recall |
| Prompts | Versioned YAML in `prompts/` | Keeps answer, judge, and rewrite prompts decoupled from code |
| Security hardening | Delimited prompt templates, secret `repr` redaction, corpus symlink/size checks, file locking | Prevents prompt boundary bleed, secret leakage in logs, and concurrent metrics corruption |

**Known limitations:**
- Compact corpus and eval set (3 docs / 18 sections, 52 questions): a single query shifts recall by 2.1 percentage points.
- Single-run eval snapshots (no multi-seed variance measurement yet) and lexical weight tuned on the same dataset reported above.

## Project structure

```text
data/corpus/     HR, IT, and Finance markdown knowledge base
ingest/          chunking.py (headings & fixed) and ingest.py CLI
src/             main.py + Clean Architecture layers (domain, application, infrastructure, interfaces)
prompts/         answer.yaml, judge.yaml, rewrite.yaml
evals/           dataset.jsonl, label.py, runner.py, results/
tests/           147 offline pytest tests (86% coverage)
docs/            architecture.md, evals.md, ai-usage.md
```

## License

MIT — see [LICENSE](./LICENSE).
