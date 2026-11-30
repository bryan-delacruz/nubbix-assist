# Nubbix Assist

Asistente de conocimiento interno de Nubbix. Responde preguntas de los empleados sobre las políticas de HR, el manual de IT y los procesos de Finance usando solo la documentación oficial, y **cita los fragmentos** en los que se apoya. Si la respuesta no está en la documentación, lo dice en lugar de inventar.

Proyecto Integrador del Módulo 2 — AI Engineering (Henry). Sistema RAG con 2 estrategias de chunking, índice en Chroma, búsqueda híbrida (BM25 + vectorial con Reciprocal Rank Fusion), generación con citas y evals que miden retrieval y generación por separado.

| Recall@4 | Groundedness | Rechazo fuera de alcance | Costo por consulta | Tests |
|---|---|---|---|---|
| 96,8 % (100 % con multi-query) | 98,9 % (juez: Claude Haiku) | 5/5 | ~$0,0002 | 143, sin APIs |

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (una vez por estrategia)"]
        C[(data/corpus/*.md)] --> K[Chunking<br/>headings o fixed] --> E[Embeddings<br/>text-embedding-3-small] --> DB[(Chroma<br/>una colección por estrategia)]
    end
    subgraph Consulta["Consulta (cada pregunta)"]
        Q[Pregunta] --> V[Vectorial<br/>coseno]
        Q --> L[Léxica<br/>BM25]
        V --> F[RRF]
        L --> F
        F --> T[Top 4 chunks] --> G[LLM<br/>gpt-6-luna] --> J[JSON con citas]
    end
    DB -.-> V
    DB -.-> L
```

## Instalación

Requisitos: Python 3.12, [uv](https://docs.astral.sh/uv/) (o `pip`) y una API key de OpenAI con créditos ([platform.openai.com/api-keys](https://platform.openai.com/api-keys)). Se usa para los embeddings, las respuestas y la reformulación.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env    # completar OPENAI_API_KEY (y ANTHROPIC_API_KEY para el juez de los evals)
```

Los 3 documentos del corpus ya están en [`data/corpus/`](data/corpus/), sin modificar.

## Uso

**1. Indexar** (de cero, un comando por estrategia; cuesta unos $0,0001):

```bash
python -m ingest.ingest --strategy headings
python -m ingest.ingest --strategy fixed
```

**2. Preguntar:**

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

Opciones: `--strategy headings|fixed`, `--mode hybrid|vector|lexical`, `--top-k N` (4 por defecto) y `--provider openai|gemini|anthropic`. `chunk_id` y `source` permiten rastrear cada cita hasta su documento. stdout recibe solo el JSON; cada consulta agrega una línea a `data/metrics.jsonl` con tokens, latencia y costo.

**3. Evaluar:**

```bash
python -m evals.runner --judge-provider anthropic       # retrieval y generación de las 2 estrategias (~$0,03)
python -m evals.runner --retrieval-only                 # solo retrieval, casi gratis
```

**4. Tests:** `python -m pytest --cov` (143 tests en unos 3 segundos, sin llamar a ninguna API).

## Cómo probar los extra credits

| Extra credit | Comando |
|---|---|
| UI con citas navegables | `streamlit run src/interfaces/streamlit_app.py` y abrir http://localhost:8501 |
| Query rewriting / multi-query | `python -m src.main "plata internet casa" --rewrite` |
| Re-ranking con cross-encoder | `uv pip install -r requirements-rerank.txt` y después `python -m src.main "plata internet casa" --rerank` |
| Medición de los 2 últimos contra la búsqueda base | `python -m evals.runner --extras` (necesita las dependencias del re-ranking) |

En la UI, cada `[id]` de la respuesta es un link al chunk citado y cada chunk abre su documento con el fragmento resaltado. La barra lateral tiene interruptores para reformular y re-rankear. La primera vez, el re-ranking descarga el modelo de Hugging Face (unos 470 MB) y corre en la CPU.

## Corpus

| Documento | Temas |
|---|---|
| `hr_policies.md` | Licencias, home office, enfermedad, cumpleaños, feriados, beneficios |
| `it_manual.md` | Accesos, equipos, contraseñas y MFA, backups, mesa de ayuda, offboarding |
| `finance_processes.md` | Reintegros y viáticos, compras, sueldos, capacitación, bonos, facturación |

8,3 KB y 6 secciones por documento. Algunos temas cruzan documentos: el crédito de capacitación aparece en HR (monto) y en Finance (cómo se rinde).

## Chunking: comparación y decisión

| | `headings` | `fixed` |
|---|---|---|
| Regla | Un chunk por sección `##`, con el título del documento | Ventanas de 400 caracteres con 100 de solapamiento, cortadas en límites de palabra, con el título y la sección donde empiezan |
| Chunks | 18 | 27 (la consigna pide al menos 20 en una estrategia) |

Retrieval con el mismo dataset (47 preguntas con respuesta), el mismo `top_k = 4` y búsqueda híbrida:

| Estrategia | Precision@4 | Recall@4 | Hit rate@4 | MRR | Groundedness | Rechazos indebidos |
|---|---|---|---|---|---|---|
| **headings** | 27,7 % | **96,8 %** | **97,9 %** | **0,878** | **98,9 %** | **1/47** |
| fixed | 30,3 % | 92,5 % | 93,6 % | 0,833 | 97,7 % | 3/47 |

**Decisión: `headings`.** Encuentra más evidencia (recall), la pone más arriba (MRR) y produce respuestas mejor fundadas. Los errores de `fixed` vienen de los cortes: cuando una regla queda partida entre dos ventanas, el modelo recibe solo una mitad. `fixed` tiene mejor precision solo porque el solapamiento repite cada frase en 2 chunks, así que hay más chunks que cuentan como esperados; las dos están cerca de su techo (28,7 % y 33,5 %).

## Búsqueda híbrida

`score(chunk) = 1 / (60 + posición vectorial) + 0,5 / (60 + posición léxica)`

- **Reciprocal Rank Fusion:** combina posiciones, no puntajes, porque el coseno (0 a 1) y BM25 (sin tope) no son comparables. k = 60 es el valor del paper original.
- **Peso léxico 0,5:** de los pesos 1, 0,5 y 0,25, fue el de mejor MRR sin perder recall.
- **BM25** sobre palabras en minúsculas y sin acentos, que conserva términos como `#people-avisos` o `25,000`.
- **Cada una rescata a la otra:** en "¿Qué se publica en #nubbix-family?" la léxica pone el chunk correcto primero y la vectorial segundo; en "café con wifi abierto" (sinónimo de "Wi-Fi pública") la léxica no lo encuentra y la vectorial sí.
- **Resultado honesto:** en este corpus chico, la búsqueda vectorial sola rinde un poco mejor (recall 97,9 %). Se mantiene la híbrida porque lo pide la consigna y porque protege los términos exactos. Con `--mode vector` se usa solo la vectorial.

## Resultados de los evals

**Golden dataset:** [`evals/dataset.jsonl`](evals/dataset.jsonl), con 52 preguntas: directas, con sinónimos, con términos exactos, con distractor cercano, que cruzan documentos o secciones, de varias partes, mal formuladas y 5 fuera de alcance. Cada pregunta guarda la frase exacta del corpus que la responde, y `python -m evals.label` marca los chunks esperados **de cada estrategia** con ese mismo criterio.

**Retrieval y generación se miden por separado.** Retrieval: precision, recall, hit rate y MRR (tabla de arriba). Generación: un LLM juez ([`prompts/judge.yaml`](prompts/judge.yaml), Claude Haiku, de otra familia que el modelo que responde) decide si cada afirmación se sostiene en los chunks citados. Con `headings`, 98,9 % de groundedness y el 100 % de las respuestas cita al menos un chunk esperado.

**Rechazo honesto (bonus):** las 5 preguntas fuera de alcance se rechazan con una frase fija, *"No encontré esa información en la documentación interna de Nubbix."*, y `chunks_related` queda vacío. Si solo una parte de la pregunta está fuera de alcance, responde la otra parte.

**Extra credits** (headings, híbrida, `top_k = 4`):

| Variante | Recall@4 | MRR | MRR en las 8 preguntas mal formuladas | Latencia de búsqueda |
|---|---|---|---|---|
| Base | 96,8 % | 0,878 | 0,719 | 0,39 s |
| **Multi-query** | **100 %** | **0,973** | **0,906** | 2,76 s |
| Re-ranking | 95,7 % | 0,925 | 0,646 | 1,02 s |
| Ambos | 97,9 % | 0,930 | 0,674 | 2,90 s |

Multi-query es la mejora más grande, a unos $0,00005 por consulta. El re-ranking ordena mejor las preguntas bien escritas, pero empeora las telegráficas porque compara contra la pregunta original. Los dos quedan opcionales.

Detalle por tipo de pregunta, casos concretos y análisis: [docs/evals.md](docs/evals.md).

## Decisiones técnicas

| Decisión | Elección | Motivo |
|---|---|---|
| Embeddings | `text-embedding-3-small`, 1536 dimensiones | $0,02 por millón de tokens (verificado el 2026-11-29), multilingüe, sin modelos locales. El mismo modelo indexa y consulta; si no coinciden, la consulta falla con un aviso |
| Vector DB | Chroma persistente en `data/chroma/`, distancia coseno | Local y sin servidor. Una colección por estrategia, así se comparan |
| Búsqueda híbrida | BM25 (`rank-bm25`) + vectorial, RRF con k = 60 y peso léxico 0,5 | Ver "Búsqueda híbrida" |
| `top_k` | 4 | Cubre preguntas de 2 secciones con margen para un distractor |
| LLM | `gpt-6-luna` | $0,10 / $0,50 por millón de tokens, el más rápido en el M1 |
| Prompts | YAML versionados en `prompts/` | Respuesta, juez y reformulación fuera del código |
| Arquitectura | Clean Architecture dentro de `src/` | Las capas no cambian la estructura que pide la consigna. Ver [docs/architecture.md](docs/architecture.md) |

## Limitaciones

- El corpus y el dataset son chicos (18 secciones, 52 preguntas): una pregunta mueve 2,1 puntos de recall.
- Cada número sale de una corrida; el LLM y el juez no responden siempre igual.
- El peso léxico se eligió con el mismo dataset que se reporta.
- Las preguntas las propuso la IA y se verificaron contra el corpus, sin una segunda revisión humana.

## Estructura

```text
data/corpus/     los 3 documentos provistos
ingest/          chunking.py (las 2 estrategias) e ingest.py (comando de ingesta)
src/             main.py (comando de consulta) y las capas domain, application, infrastructure e interfaces
prompts/         answer.yaml, judge.yaml y rewrite.yaml
evals/           dataset.jsonl, questions.py, label.py, runner.py y results/
tests/           tests de pytest, sin APIs
docs/            architecture.md, evals.md y ai-usage.md
```

| Documento | Contenido |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Capas de Clean Architecture, puertos y adaptadores, y cómo se aplica SOLID |
| [docs/evals.md](docs/evals.md) | Dataset por tipo, comparación completa por modo de búsqueda, casos concretos, groundedness y extra credits |
| [docs/ai-usage.md](docs/ai-usage.md) | Cómo se usó IA en el desarrollo y qué se corrigió al medir |
