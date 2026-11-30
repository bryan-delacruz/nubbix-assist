# Nubbix Assist

Asistente de conocimiento interno de Nubbix. Responde las preguntas de los empleados sobre políticas de HR, el manual de IT y los procesos de Finance usando solo la documentación oficial, y **cita los fragmentos** en los que se apoya. Si la respuesta no está en la documentación, lo dice en lugar de inventar.

Proyecto Integrador del Módulo 2 — AI Engineering (Henry). Es un sistema RAG: ingesta con 2 estrategias de chunking, índice en Chroma, búsqueda híbrida (BM25 + vectorial con Reciprocal Rank Fusion), generación con citas y evals que miden retrieval y generación por separado.

| Recall@4 (estrategia elegida) | Groundedness | Rechazo correcto fuera de alcance | Costo por consulta | Tests |
|---|---|---|---|---|
| 96,8 % (100 % con multi-query) | 98,9 % (juez: Claude Haiku) | 5/5 | ~$0,0002 | 141, sin APIs |

## Cómo funciona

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

Ingesta y consulta son procesos separados: la ingesta construye el índice en `data/chroma/` y la consulta solo lo lee.

## Instalación

Requisitos: Python 3.12, [uv](https://docs.astral.sh/uv/) (o `pip`) y una API key de OpenAI con créditos ([platform.openai.com/api-keys](https://platform.openai.com/api-keys)). La key se usa para los embeddings y, por defecto, para responder y juzgar.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env    # completar OPENAI_API_KEY
```

Los 3 documentos del corpus ya están en [`data/corpus/`](data/corpus/), sin modificar.

## Uso

**1. Indexar** (de cero, un comando por estrategia; cuesta unos $0,0001):

```bash
python -m ingest.ingest --strategy headings
python -m ingest.ingest --strategy fixed
```

```text
headings: 18 chunks indexados · 1536 dimensiones · 2375 tokens · $0.000048 · 3.4 s
fixed: 27 chunks indexados · 1536 dimensiones · 3454 tokens · $0.000069 · 0.97 s
```

Para leer los chunks antes de indexar: `python -m ingest.chunking --strategy fixed`.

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
      "content": "# Políticas de Recursos Humanos - Nubbix\n## Licencias y Vacaciones\nTodos los empleados con más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. [...]\n- Matrimonio: 10 días corridos.\n[...]",
      "score": 0.0246
    }
  ]
}
```

| Opción | Valores | Por defecto |
|---|---|---|
| `--strategy` | `headings`, `fixed` | `headings` (la elegida con los evals) |
| `--mode` | `hybrid`, `vector`, `lexical` | `hybrid` |
| `--top-k` | chunks que recibe el LLM | `4` |
| `--provider` | `openai`, `gemini`, `anthropic` | `LLM_PROVIDER` del `.env` |

- `chunks_related` contiene solo los chunks que la respuesta cita. `chunk_id` es `<documento>_<n>` y `source` es el archivo de origen, así cada cita se rastrea hasta el documento.
- `score` es el puntaje del retrieval: RRF en modo híbrido, similitud coseno en `vector`, BM25 en `lexical`.
- stdout recibe solo el JSON; los avisos van a stderr. Código de salida `0` si respondió (también si respondió que no tiene la información), `1` si falló y `2` si falta configuración o el índice.
- Cada consulta agrega una línea a `data/metrics.jsonl` con estrategia, modo, tokens, latencia y costo.

**3. Evaluar:**

```bash
python -m evals.runner --retrieval-only                 # solo retrieval: centavos de embeddings (guarda *_retrieval.json)
python -m evals.runner --judge-provider anthropic       # retrieval + generación (~$0,03)
python -m evals.runner --extras                         # extra credits: multi-query y re-ranking contra la base
```

Guarda el detalle en [`evals/results/`](evals/results/).

**4. Tests:**

```bash
python -m pytest --cov
```

141 tests en unos 3 segundos, con 86 % de cobertura de `src/`, `ingest/` y `evals/`. `tests/test_architecture.py` verifica la regla de dependencias de las capas (ver "Arquitectura"). No llaman a ninguna API: usan un LLM falso, embeddings falsos de bolsa de palabras y un Chroma real en una carpeta temporal. No tocan `data/chroma/` ni `data/metrics.jsonl`.

## Corpus

| Documento | Secciones | Temas |
|---|---|---|
| `hr_policies.md` | 6 | Licencias y vacaciones, home office, enfermedad, cumpleaños, feriados, beneficios |
| `it_manual.md` | 6 | Accesos, equipos, contraseñas y MFA, datos y backups, mesa de ayuda, offboarding |
| `finance_processes.md` | 6 | Reintegros y viáticos, compras, sueldos, capacitación, bonos, facturación |

Son 8,3 KB en total. Algunos temas cruzan documentos: el crédito de capacitación aparece en HR (monto) y en Finance (cómo se rinde); el robo de una notebook en un viaje está en IT y deriva a Finance para el reintegro.

## Estrategias de chunking

| | `headings` | `fixed` |
|---|---|---|
| Regla | Un chunk por sección `##` | Ventanas de 400 caracteres con 100 de solapamiento, cortadas en límites de palabra |
| Mira la estructura | Sí | No: una ventana puede empezar a mitad de una sección o abarcar dos |
| Contexto agregado | Título del documento | Título del documento y de la sección donde empieza la ventana |
| Chunks | 18 (de 314 a 598 caracteres) | 27 (de 408 a 490 caracteres) |

Por qué esos parámetros: una sección ocupa entre 300 y 650 caracteres, así que con 400 casi todas quedan partidas en 2 ventanas, que es lo que diferencia a `fixed` de `headings`. El solapamiento de 25 % evita que una regla corta ("Matrimonio: 10 días corridos") quede cortada entre dos ventanas. La consigna pide al menos 20 chunks en alguna estrategia: `fixed` tiene 27.

## Golden dataset

[`evals/dataset.jsonl`](evals/dataset.jsonl): **52 preguntas**, 47 con respuesta y 5 fuera de alcance.

| Tipo | Cantidad | Ejemplo |
|---|---|---|
| direct | 8 | ¿Con cuánta anticipación tengo que pedir las vacaciones? |
| synonym | 8 | ¿Cuánta plata me dan por mes para pagar internet en casa? |
| exact_term | 6 | ¿Qué se publica en #nubbix-family? |
| distractor | 7 | ¿Cuántos días me corresponden por casamiento? (convive con otras 3 licencias) |
| cross_doc | 3 | ¿Cuánta plata tengo por año para capacitación y cómo la rindo? (HR + Finance) |
| cross_section | 3 | Si me roban la notebook en un viaje, ¿qué hago y puedo pedir reintegro? |
| multi_part | 2 | Me voy de la empresa: ¿qué pasa con mis accesos y con la notebook? |
| badly_phrased | 8 | "plata internet casa", "pass vence?", "me afanaron la compu q hago" (telegráficas, informales o con errores) |
| partial_scope | 2 | ¿Cuántos días me dan por casamiento y la oficina tiene estacionamiento? (responde una parte, no rechaza todo) |
| out_of_scope | 5 | ¿Nubbix tiene estacionamiento para empleados? |

**Cómo se etiquetó:** cada pregunta guarda la frase exacta del corpus que la responde ([`evals/questions.py`](evals/questions.py)). `python -m evals.label` marca como esperados, **para cada estrategia**, los chunks que contienen esa frase. Las 2 estrategias se etiquetan con el mismo criterio, y el script falla si una frase no aparece completa en algún chunk. Las preguntas las propuso la IA y se revisaron contra el corpus una por una.

## Resultados: comparación de chunking

Mismo dataset, mismo `top_k = 4`, mismo modelo de embeddings. 47 preguntas con respuesta.

| Estrategia | Modo | Precision@4 | Recall@4 | Hit rate@4 | MRR |
|---|---|---|---|---|---|
| headings | vector | 28,2 % | 97,9 % | 97,9 % | 0,936 |
| headings | lexical | 22,3 % | 77,7 % | 78,7 % | 0,711 |
| **headings** | **hybrid (peso léxico 0,5)** | **27,7 %** | **96,8 %** | **97,9 %** | **0,878** |
| fixed | vector | 31,9 % | 95,7 % | 95,7 % | 0,834 |
| fixed | lexical | 23,4 % | 72,3 % | 76,6 % | 0,630 |
| fixed | hybrid (peso léxico 0,5) | 30,3 % | 92,5 % | 93,6 % | 0,833 |

Generación con búsqueda híbrida (respuestas de `gpt-6-luna`, juez `claude-haiku-5-5`):

| Estrategia | Groundedness | Respuestas 100 % fundadas | Cita un chunk esperado | Rechazo correcto | Rechazo indebido | Costo de la corrida |
|---|---|---|---|---|---|---|
| **headings** | **98,9 %** | **97,8 %** | **100 %** | 5/5 | 1/47 | $0,0164 |
| fixed | 97,7 % | 95,5 % | 95,5 % | 5/5 | 3/47 | $0,0161 |

Fuente: [`evals/results/summary.json`](evals/results/summary.json) y el detalle por pregunta en `headings.json` y `fixed.json`.

**Decisión: `headings`.** Gana en lo que más importa para un asistente que cita:
- **Recall:** 96,8 % contra 92,5 % con búsqueda híbrida. Con `fixed`, una pregunta que necesita 2 secciones (q29, sobre facturas) pierde una de las 2: la ventana que la contiene empieza en otra sección.
- **MRR:** 0,878 contra 0,833: el chunk correcto llega más arriba.
- **Generación:** 97,8 % de respuestas 100 % fundadas contra 95,5 %, y 1 rechazo indebido contra 3. Los problemas de `fixed` vienen de los cortes: en q28 razonó mal sobre el monto ("los USD 700 no superan el crédito de USD 500") con 2 ventanas parciales de la misma sección, y rechazó q29, q46 y q49 porque el chunk correcto no llegó al contexto. En `headings`, la respuesta `partial` (q26) es una inferencia razonable que el juez marcó con rigor ("un curso de cocina no está relacionado con la función técnica") y el rechazo indebido es q49, "pass vence?", la pregunta más telegráfica del dataset: con multi-query sí se encuentra (ver "Extra credits").
- **Variación entre corridas:** en corridas anteriores, con 39 preguntas, `headings` tuvo entre 98,7 % y 100 % de groundedness y `fixed` entre 94,7 % y 96,0 %. La ventaja de `headings` se repite en todas las corridas; el número exacto varía 1 o 2 puntos.
- **Trade-off:** `fixed` tiene mejor precision (30,3 % contra 27,7 %), pero no porque recupere mejor: el solapamiento repite cada frase en hasta 2 chunks, así que hay más chunks que cuentan como esperados. El techo de precision@4 es 28,7 % para `headings` y 33,5 % para `fixed` (chunks esperados por pregunta ÷ 4): las 2 están cerca de su techo. Por eso precision se lee junto con recall y MRR.

## Búsqueda híbrida

**Método:** Reciprocal Rank Fusion (RRF) sobre el ranking vectorial y el léxico:

`score(chunk) = 1 / (60 + posición vectorial) + 0,5 / (60 + posición léxica)`

- **Por qué RRF y no una suma de puntajes:** el coseno va de 0 a 1 y BM25 no tiene tope. RRF solo usa posiciones, así que no hace falta normalizar ni calibrar escalas.
- **k = 60:** el valor del paper original (Cormack et al., 2009). Suaviza la diferencia entre el puesto 1 y el 2.
- **Peso léxico 0,5:** se compararon 1, 0,5 y 0,25 con las primeras 44 preguntas, y 0,5 dio el mejor MRR sin perder recall. Con las 52 actuales, 0,5 sigue mejor que 1 (MRR 0,878 contra 0,867 en `headings`; 0,833 contra 0,790 en `fixed`), y 0,25 da un MRR apenas mayor en `headings` (0,888). Se mantuvo 0,5 para no volver a ajustar el peso con el mismo dataset que se reporta.
- **Léxica:** BM25 (`rank-bm25`) sobre palabras en minúsculas y sin acentos, sin palabras vacías. Conserva enteros términos como `#people-avisos`, `25,000` e `it@nubbix.com`. El índice BM25 se arma en memoria con los textos guardados en Chroma, sin re-indexar.

**Dónde cada búsqueda rescata a la otra** (posición del primer chunk correcto, de `evals/results/*.json`):

| Pregunta | Vectorial | Léxica | Híbrida | Lectura |
|---|---|---|---|---|
| q10 "¿Qué día del mes me depositan el sueldo?" (`fixed`) | 2º | 1º | 1º | "sueldo" y "mes" aparecen tal cual en el chunk de haberes |
| q38 "¿Qué se publica en #nubbix-family?" (las 2) | 2º | 1º | 1º | El nombre exacto del canal |
| q25 crédito de capacitación (`fixed`) | 2º | 1º | 1º | "capacitación" exacto en el chunk de Finance |
| q14 "café con wifi abierto... conectarme a laburar" | 1º | no aparece | 4º | Sinónimo de "Wi-Fi pública" y "VPN": la léxica no lo encuentra |
| q13 "segundo factor al iniciar sesión" | 1º | no aparece | 2º | Sinónimo de "MFA" |

**Resultado honesto:** en este corpus la búsqueda vectorial sola tiene el mejor recall (97,9 %) y MRR. El corpus es muy chico (18 a 27 chunks) y `text-embedding-3-small` ya resuelve casi todos los términos exactos. La híbrida queda por debajo porque en las preguntas con sinónimos BM25 empuja chunks que comparten palabras comunes ("factura", "conectar"). Se mantiene la híbrida porque lo pide la consigna y porque protege los términos exactos (q10, q25, q38), que en un corpus más grande serán más difíciles para los embeddings. Con `--mode vector` se puede usar solo la vectorial.

## Rechazo honesto (bonus)

El prompt define una frase fija de rechazo ([`prompts/answer.yaml`](prompts/answer.yaml)): *"No encontré esa información en la documentación interna de Nubbix."* Así se mide de forma automática: el runner cuenta un rechazo cuando la respuesta contiene esa frase, y en ese caso `chunks_related` queda vacío.

| Estrategia | Fuera de alcance rechazadas | Preguntas con respuesta rechazadas por error |
|---|---|---|
| headings | 5/5 | 1/47 (q49, "pass vence?") |
| fixed | 5/5 | 3/47 (q29, q46, q49) |

Si solo una parte de la pregunta está fuera de alcance, el asistente responde la parte que sí está y aclara la otra (q43 y q44): solo cuenta como rechazo una respuesta que es únicamente la frase de rechazo.

Ejemplo, una pregunta con una trampa: el corpus habla de la licencia del progenitor **no gestante**, pero no de la persona gestante.

```bash
python -m src.main "¿Cuántas semanas de licencia por maternidad tiene la persona gestante?"
```

```json
{
  "user_question": "¿Cuántas semanas de licencia por maternidad tiene la persona gestante?",
  "system_answer": "No encontré esa información en la documentación interna de Nubbix.",
  "chunks_related": []
}
```

## Evaluación de groundedness

Un LLM juez ([`prompts/judge.yaml`](prompts/judge.yaml)) recibe la pregunta, la respuesta y **solo los chunks que la respuesta cita**, y decide si cada afirmación está respaldada: `grounded` (1), `partial` (0,5) o `not_grounded` (0). No juzga si la respuesta es completa: eso lo cubre el retrieval.

- **El juez es de otra familia que el modelo que responde** (Claude Haiku juzga a gpt-6-luna), para evitar que un modelo apruebe su propio estilo. Se cambia con `--judge-provider`.
- **Los errores del juez no cuentan como respuestas malas:** si el juez no devuelve un JSON válido en 2 intentos, la pregunta queda fuera del promedio y se reporta en `judge_errors`. En una primera corrida, 4 respuestas figuraban como `not_grounded` por esto: Haiku había cortado el JSON con un límite de 500 tokens. Con 1024 tokens y un reintento, los errores pasaron a 0.

## Decisiones técnicas

| Decisión | Elección | Motivo |
|---|---|---|
| Embeddings | `text-embedding-3-small` (OpenAI), 1536 dimensiones | $0,02 por millón de tokens (verificado el 2026-11-29 en la página del modelo): indexar todo cuesta $0,0001. Multilingüe, sin descargar modelos locales. El mismo modelo indexa y consulta; el retriever falla si el índice se creó con otro |
| Vector DB | Chroma persistente en `data/chroma/` | Local, sin servidor. Una colección por estrategia (`nubbix_headings`, `nubbix_fixed`) |
| Distancia | Coseno (`hnsw:space = cosine`) | La estándar para embeddings de texto; el score se reporta como similitud (1 − distancia) |
| Búsqueda léxica | BM25 en memoria (`rank-bm25`) | Con 27 chunks como máximo, armarlo al abrir el retriever tarda milisegundos |
| Fusión | RRF, k = 60, peso léxico 0,5 | Ver "Búsqueda híbrida" |
| `top_k` | 4 | Cubre las preguntas de 2 secciones con margen para un distractor. Es el mismo para las 2 estrategias en los evals |
| LLM | `gpt-6-luna` con `reasoning.effort = none` | El que ganó en el M1: $0,10 / $0,50 por millón de tokens y el más rápido. Proveedores reutilizados del M1: se cambia con `LLM_PROVIDER` |
| Citas | El LLM devuelve `cited_chunks`; se descartan IDs que no estaban en el contexto | El modelo no puede citar algo que no leyó. Los descartes se avisan por stderr |
| Prompts | YAML versionados en `prompts/` | Como en el M1: el prompt se trata como código |
| Recall | Por frase de evidencia, no por chunk | Con `fixed` una frase puede estar en 2 chunks por el solapamiento; recuperar uno ya alcanza |

## Costos

| Operación | Costo |
|---|---|
| Indexar las 2 estrategias | ~$0,0001 |
| Una consulta (embedding + respuesta) | ~$0,0001 a $0,0002 |
| Evals completos (104 respuestas + 92 juicios) | ~$0,033 |
| Multi-query (extra credit), por consulta | ~$0,00005 más |
| Re-ranking (extra credit) | $0: corre en la CPU |

## Limitaciones

- **Corpus y dataset chicos:** 18 secciones y 52 preguntas. Una pregunta equivale a 2,1 puntos de recall; las diferencias entre estrategias son consistentes, pero no estadísticamente fuertes.
- **El peso léxico se ajustó con el mismo dataset que se reporta.**
- **Cada número sale de una corrida:** el LLM no responde siempre igual.
- **El juez también es un LLM:** puede equivocarse. Sus veredictos `partial` y `not_grounded` se revisaron a mano (ver q18 y q22).
- **Las preguntas las propuso la IA:** se revisaron contra el corpus, pero sin una segunda persona.
- **La consulta no tiene guardrails de seguridad** como el M1 (injection, exfiltración): queda como trabajo futuro.

## Extra credits

Los 3 están implementados y medidos. Ninguno cambia el comportamiento por defecto: se activan con una opción.

### UI mínima con citas navegables

```bash
streamlit run src/interfaces/streamlit_app.py
```

Pregunta, respuesta y fuentes. Cada `[id]` de la respuesta es un link al chunk citado, y cada chunk abre su documento completo con el fragmento resaltado. La barra lateral elige estrategia, modo, `top_k` y los otros 2 extra credits, y muestra los chunks recuperados que no se citaron. Es otra interfaz sobre el mismo caso de uso que la CLI: no se tocó el dominio ni la aplicación para agregarla.

### Multi-query y re-ranking

```bash
python -m src.main "plata internet casa" --rewrite             # multi-query
python -m src.main "plata internet casa" --rerank              # re-ranking
uv pip install -r requirements-rerank.txt                      # solo para --rerank (torch y sentence-transformers)
python -m evals.runner --extras                                # la comparación de abajo
```

- **Multi-query** ([`prompts/rewrite.yaml`](prompts/rewrite.yaml)): `gpt-6-luna` genera 3 variantes de la pregunta con el vocabulario formal de una política ("estipendio", "licencia", "credenciales"). Se busca con la original y las variantes, y los 4 rankings se fusionan con RRF. Si el LLM falla, se busca solo con la original.
- **Re-ranking**: el cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (entrenado con mMARCO, que incluye español) lee la pregunta y cada chunk juntos y reordena los 10 mejores candidatos de la búsqueda híbrida. Corre en la CPU, sin costo; la primera vez descarga el modelo (unos 470 MB).

Medición con `headings`, búsqueda híbrida, `top_k = 4` y las 47 preguntas con respuesta. La columna "mal formuladas" usa solo las 8 preguntas `badly_phrased`:

| Variante | Precision@4 | Recall@4 | Hit rate@4 | MRR | MRR mal formuladas | Recall mal formuladas | Latencia de búsqueda |
|---|---|---|---|---|---|---|---|
| Base (híbrida) | 27,7 % | 96,8 % | 97,9 % | 0,878 | 0,719 | 87,5 % | 0,39 s |
| **Multi-query** | **28,7 %** | **100 %** | **100 %** | **0,973** | **0,906** | **100 %** | 2,76 s |
| Re-ranking | 27,7 % | 95,7 % | 95,7 % | 0,925 | 0,646 | 75,0 % | 1,02 s |
| Multi-query + re-ranking | 28,2 % | 97,9 % | 97,9 % | 0,930 | 0,674 | 87,5 % | 2,90 s |

Fuente: [`evals/results/extras_headings.json`](evals/results/extras_headings.json).

- **Multi-query es la mejora más grande del proyecto:** el MRR pasa de 0,878 a 0,973 y el recall llega a 100 %. En las preguntas mal formuladas, el MRR sube de 0,719 a 0,906: "pass vence?" (q49), que la base no encontraba, aparece. Cuesta unos $0,00005 y unos 2,4 segundos más por consulta, por la llamada extra al LLM.
- **El re-ranking ayuda con preguntas bien escritas y empeora con las mal escritas:** sube el MRR general (0,878 a 0,925) porque ordena mejor los candidatos que ya estaban, pero baja el de las mal formuladas (0,719 a 0,646). El cross-encoder compara contra la pregunta original: "pass vence?" no se parece a ningún chunk, así que reordena casi al azar. Por la misma razón, combinarlo con multi-query da menos que multi-query solo.
- **Decisión:** los 2 quedan opcionales y apagados por defecto, porque la base ya cumple la rúbrica y los 2 suman latencia. Para un despliegue real con empleados que escriben rápido, conviene activar `--rewrite`. Una mejora posible, no implementada: que el re-ranking compare contra la primera variante reformulada y no contra la pregunta original.

## Arquitectura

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

La regla de dependencias no depende de la disciplina: [`tests/test_architecture.py`](tests/test_architecture.py) falla si `domain` o `application` importan una capa externa o un SDK.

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
tests/                       141 tests de pytest, sin APIs
docs/ai-usage.md             cómo se usó IA en el desarrollo
```

Más detalle sobre el uso de IA en el desarrollo: [docs/ai-usage.md](docs/ai-usage.md).
