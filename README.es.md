# Nubbix Assist

[![CI](https://github.com/bryan-delacruz/nubbix-assist/actions/workflows/ci.yml/badge.svg)](https://github.com/bryan-delacruz/nubbix-assist/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Hybrid_BM25_%2B_Vector-10B981?style=flat-square)
![Chroma](https://img.shields.io/badge/Chroma-Vector_DB-FF6F00?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)

[🇺🇸 Read in English](./README.md)

**Asistente RAG de conocimiento interno** que responde preguntas sobre políticas de HR, manual de IT y procesos de Finance usando estrictamente la documentación oficial —con **citas navegables por fragmento**, **rechazo determinístico fuera de alcance**, **búsqueda híbrida (BM25 + vectorial con RRF)**, **multi-query rewriting**, **re-ranking con cross-encoder**, **UI en Streamlit** y evaluaciones separadas de retrieval y generación.

Forma parte de la **suite Nubbix AI**, junto con [Nubbix Triage](https://github.com/bryan-delacruz/nubbix-triage) (clasificación estructurada de tickets con LLMs) y [Nubbix Desk](https://github.com/bryan-delacruz/nubbix-desk) (mesa de ayuda multi-agente con LangGraph + MCP).

| Recall@4 | Groundedness | Rechazo fuera de alcance | Costo por consulta | Tests automatizados |
| --- | --- | --- | --- | --- |
| **96,8 %** (**100 %** con multi-query) | **98,9 %** (juez: Claude Haiku) | **5/5** | ~\$0,0002 | **147** offline (86 % cov) |

---

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (por estrategia de chunking)"]
        C[(data/corpus/*.md)] --> K[Chunking<br/>headings o fixed] --> E[Embeddings<br/>text-embedding-3-small] --> DB[(Chroma<br/>una colección por estrategia)]
    end
    subgraph Consulta["Pipeline de consulta"]
        Q[Pregunta] --> V[Vectorial<br/>coseno]
        Q --> L[Léxica<br/>BM25]
        V --> F[RRF]
        L --> F
        F --> T[Top 4 chunks] --> G[LLM<br/>gpt-6-luna] --> J[JSON con citas]
    end
    DB -.-> V
    DB -.-> L
```

Implementado con Clean Architecture dentro de `src/` (`domain`, `application`, `infrastructure`, `interfaces`). Ver [docs/architecture.md](./docs/architecture.md).

---

## Instalación y uso rápido

**Requisitos:** Python 3.12, [uv](https://docs.astral.sh/uv/) (o `pip`) y una API key de OpenAI (y opcionalmente `ANTHROPIC_API_KEY` para el juez LLM de las evaluaciones).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

**1. Indexar el corpus** (~\$0,0001):

```bash
python -m ingest.ingest --strategy headings
python -m ingest.ingest --strategy fixed
```

**2. Consultar por CLI:**

```bash
python -m src.main "¿Cuántos días me corresponden por casamiento?"
```

Opciones: `--strategy headings|fixed`, `--mode hybrid|vector|lexical`, `--top-k N`, `--provider openai|gemini|anthropic`, `--rewrite` y `--rerank`. `stdout` emite JSON puro y cada consulta registra tokens, latencia y costo en `data/metrics.jsonl`.

**3. Interfaz web y mejoras opcionales de retrieval:**

| Capacidad | Comando |
| --- | --- |
| UI en Streamlit con citas `[id]` clicables y resaltado | `streamlit run src/interfaces/streamlit_app.py` |
| Reformulación multi-query | `python -m src.main "plata internet casa" --rewrite` |
| Re-ranking con cross-encoder en CPU | `uv pip install -r requirements-rerank.txt && python -m src.main "plata internet casa" --rerank` |
| Benchmark comparativo de variantes | `python -m evals.runner --extras` |

**4. Evaluar y correr tests:**

```bash
python -m evals.runner --judge-provider anthropic
python -m evals.runner --retrieval-only
python -m pytest --cov    # 147 tests offline (86 % cobertura, sin APIs)
```

---

## Resultados experimentales

### Comparación de chunking (`headings` vs. `fixed`, `top_k = 4`, híbrida)

| Estrategia | Chunks | Precision@4 | Recall@4 | Hit rate@4 | MRR | Groundedness | Rechazos indebidos |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`headings`** *(elegida)* | 18 | 27,7 % | **96,8 %** | **97,9 %** | **0,878** | **98,9 %** | **1/47** |
| `fixed` (400 chars / 100 overlap) | 27 | 30,3 % | 92,5 % | 93,6 % | 0,833 | 97,7 % | 3/47 |

`headings` evita cortar reglas entre ventanas y logra mayor recall, mejor MRR y menos rechazos indebidos.

### Variantes de retrieval sobre el dataset de 52 preguntas

| Variante | Recall@4 | MRR | MRR (8 preguntas mal formuladas) | Latencia |
| --- | :---: | :---: | :---: | :---: |
| Base híbrida (RRF `k=60`, peso léxico `0,5`) | 96,8 % | 0,878 | 0,719 | 0,39 s |
| **Multi-query** | **100 %** | **0,973** | **0,906** | 2,76 s |
| Re-ranking cross-encoder | 95,7 % | 0,925 | 0,646 | 1,02 s |
| Ambos | 97,9 % | 0,930 | 0,674 | 2,90 s |

Detalle completo en [docs/evals.md](./docs/evals.md).

## Limitaciones conocidas

- Corpus y dataset compactos (3 documentos / 18 secciones, 52 preguntas): una pregunta desplaza 2,1 puntos porcentuales de recall.
- Mediciones obtenidas en una corrida por configuración y peso léxico seleccionado sobre el mismo dataset reportado.

## Licencia

MIT — ver [LICENSE](./LICENSE).
