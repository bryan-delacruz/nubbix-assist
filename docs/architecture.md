# Arquitectura

Clean Architecture dentro de la estructura que pide la consigna (`ingest/`, `src/`, `evals/`): las capas viven en `src/` y la regla es que las dependencias apuntan siempre hacia adentro.

```mermaid
flowchart LR
    subgraph Externas["Puntos de entrada"]
        CLI[src/main.py<br/>src/interfaces/cli.py]
        ING[ingest/ingest.py]
        EV[evals/runner.py]
    end
    CR[src/interfaces/container.py<br/>composition root]
    subgraph App["src/application"]
        AQ[AnswerQuestion]
        HR[HybridRetriever]
        IC[IngestCorpus]
    end
    subgraph Dom["src/domain"]
        M[models · rules · errors]
        P[ports]
    end
    subgraph Infra["src/infrastructure"]
        OA[OpenAIEmbedder]
        CH[ChromaIndex]
        BM[BM25Index]
        LLM[llm/ OpenAI · Gemini · Anthropic]
        Y[YamlPromptRepository]
        J[JsonlMetricsRecorder]
    end
    CLI --> CR
    ING --> CR
    EV --> CR
    CR --> App
    CR --> Infra
    App --> Dom
    Infra -. implementa .-> P
```

| Capa | Qué contiene | Puede depender de |
|---|---|---|
| `src/domain/` | Entidades (`Chunk`, `ScoredChunk`, contrato JSON), reglas puras (RRF, citas, rechazo) y puertos (`Embedder`, `VectorSearch`, `LexicalSearch`, `QueryRewriter`, `Reranker`, `LLMProvider`, `MetricsRecorder`, ...) | Nada del proyecto. Solo Pydantic para el contrato |
| `src/application/` | Casos de uso: `IngestCorpus`, `HybridRetriever`, `AnswerQuestion` | `domain` |
| `src/infrastructure/` | Adaptadores: OpenAI, Chroma, BM25, proveedores LLM, prompts YAML, métricas JSONL, configuración y precios | `domain` |
| `src/interfaces/` | CLI y `Container`, el único lugar que conoce las clases concretas | Todas |
| `ingest/`, `evals/` | Puntos de entrada de la ingesta y de los evals. `ingest/chunking.py` contiene las estrategias | `src/` |

**Cómo se aplica SOLID:**
- **Responsabilidad única:** cada módulo hace una cosa: chunking, embeddings, índice vectorial, índice léxico, fusión, generación, métricas. Es la separación que pide la guía.
- **Abierto/cerrado:** cada estrategia de chunking es una clase registrada en `REGISTRY`; sumar una tercera no toca la ingesta, el retriever ni los evals. Lo mismo con un proveedor de LLM nuevo.
- **Sustitución de Liskov:** cualquier adaptador que cumple un puerto funciona igual. Los tests lo usan: corren el retriever con embeddings falsos y con un índice en memoria, sin Chroma.
- **Segregación de interfaces:** la consulta depende de `VectorSearch` (leer) y la ingesta de `VectorIndexWriter` (escribir), aunque los implemente la misma clase.
- **Inversión de dependencias:** los casos de uso reciben sus dependencias ya armadas; nunca crean un cliente de OpenAI ni abren Chroma.

La regla de dependencias no depende de la disciplina: [`tests/test_architecture.py`](../tests/test_architecture.py) falla si `domain` o `application` importan una capa externa o un SDK.

Se evitó armar un framework, como pide la guía: no hay librerías de inyección de dependencias ni registros genéricos. El `Container` es una clase de unas 55 líneas, con un método por pieza.

## Estructura

```text
data/corpus/                 los 3 documentos provistos, sin modificar
ingest/chunking.py           las 2 estrategias de chunking (headings y fixed)
ingest/ingest.py             comando de ingesta: corpus -> chunks -> embeddings -> Chroma
src/main.py                  comando de consulta
src/domain/                  modelos, reglas puras, errores y puertos
src/application/             casos de uso: ingesta, retrieval híbrido y respuesta con citas
src/infrastructure/          OpenAI, Chroma, BM25, proveedores LLM, prompts, métricas, config y precios
src/interfaces/              CLI, UI de Streamlit y composition root
prompts/                     answer.yaml (respuesta), judge.yaml (juez) y rewrite.yaml (multi-query)
evals/questions.py           preguntas con su evidencia
evals/label.py               genera dataset.jsonl con los chunks esperados por estrategia
evals/runner.py              métricas de retrieval y generación
evals/results/               resultados de cada corrida
tests/                       143 tests de pytest, sin APIs
docs/ai-usage.md             cómo se usó IA en el desarrollo
```
