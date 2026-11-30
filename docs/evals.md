# Evals en detalle

Complementa el resumen del [README](../README.md). Todos los números salen de [`evals/results/`](../evals/results/).

## Golden dataset

[`evals/dataset.jsonl`](../evals/dataset.jsonl): **52 preguntas**, 47 con respuesta y 5 fuera de alcance.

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

**Cómo se etiquetó:** cada pregunta guarda la frase exacta del corpus que la responde ([`evals/questions.py`](../evals/questions.py)). `python -m evals.label` marca como esperados, **para cada estrategia**, los chunks que contienen esa frase. Las 2 estrategias se etiquetan con el mismo criterio, y el script falla si una frase no aparece completa en algún chunk. Las preguntas las propuso la IA y se revisaron contra el corpus una por una.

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

Fuente: [`evals/results/summary.json`](../evals/results/summary.json) y el detalle por pregunta en `headings.json` y `fixed.json`.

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

El prompt define una frase fija de rechazo ([`prompts/answer.yaml`](../prompts/answer.yaml)): *"No encontré esa información en la documentación interna de Nubbix."* Así se mide de forma automática: el runner cuenta un rechazo cuando la respuesta contiene esa frase, y en ese caso `chunks_related` queda vacío.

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

Un LLM juez ([`prompts/judge.yaml`](../prompts/judge.yaml)) recibe la pregunta, la respuesta y **solo los chunks que la respuesta cita**, y decide si cada afirmación está respaldada: `grounded` (1), `partial` (0,5) o `not_grounded` (0). No juzga si la respuesta es completa: eso lo cubre el retrieval.

- **El juez es de otra familia que el modelo que responde** (Claude Haiku juzga a gpt-6-luna), para evitar que un modelo apruebe su propio estilo. Se cambia con `--judge-provider`.
- **Los errores del juez no cuentan como respuestas malas:** si el juez no devuelve un JSON válido en 2 intentos, la pregunta queda fuera del promedio y se reporta en `judge_errors`. En una primera corrida, 4 respuestas figuraban como `not_grounded` por esto: Haiku había cortado el JSON con un límite de 500 tokens. Con 1024 tokens y un reintento, los errores pasaron a 0.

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

- **Multi-query** ([`prompts/rewrite.yaml`](../prompts/rewrite.yaml)): `gpt-6-luna` genera 3 variantes de la pregunta con el vocabulario formal de una política ("estipendio", "licencia", "credenciales"). Se busca con la original y las variantes, y los 4 rankings se fusionan con RRF. Si el LLM falla, se busca solo con la original.
- **Re-ranking**: el cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (entrenado con mMARCO, que incluye español) lee la pregunta y cada chunk juntos y reordena los 10 mejores candidatos de la búsqueda híbrida. Corre en la CPU, sin costo; la primera vez descarga el modelo (unos 470 MB).

Medición con `headings`, búsqueda híbrida, `top_k = 4` y las 47 preguntas con respuesta. La columna "mal formuladas" usa solo las 8 preguntas `badly_phrased`:

| Variante | Precision@4 | Recall@4 | Hit rate@4 | MRR | MRR mal formuladas | Recall mal formuladas | Latencia de búsqueda |
|---|---|---|---|---|---|---|---|
| Base (híbrida) | 27,7 % | 96,8 % | 97,9 % | 0,878 | 0,719 | 87,5 % | 0,39 s |
| **Multi-query** | **28,7 %** | **100 %** | **100 %** | **0,973** | **0,906** | **100 %** | 2,76 s |
| Re-ranking | 27,7 % | 95,7 % | 95,7 % | 0,925 | 0,646 | 75,0 % | 1,02 s |
| Multi-query + re-ranking | 28,2 % | 97,9 % | 97,9 % | 0,930 | 0,674 | 87,5 % | 2,90 s |

Fuente: [`evals/results/extras_headings.json`](../evals/results/extras_headings.json).

- **Multi-query es la mejora más grande del proyecto:** el MRR pasa de 0,878 a 0,973 y el recall llega a 100 %. En las preguntas mal formuladas, el MRR sube de 0,719 a 0,906: "pass vence?" (q49), que la base no encontraba, aparece. Cuesta unos $0,00005 y unos 2,4 segundos más por consulta, por la llamada extra al LLM.
- **El re-ranking ayuda con preguntas bien escritas y empeora con las mal escritas:** sube el MRR general (0,878 a 0,925) porque ordena mejor los candidatos que ya estaban, pero baja el de las mal formuladas (0,719 a 0,646). El cross-encoder compara contra la pregunta original: "pass vence?" no se parece a ningún chunk, así que reordena casi al azar. Por la misma razón, combinarlo con multi-query da menos que multi-query solo.
- **Decisión:** los 2 quedan opcionales y apagados por defecto, porque la base ya cumple la rúbrica y los 2 suman latencia. Para un despliegue real con empleados que escriben rápido, conviene activar `--rewrite`. Una mejora posible, no implementada: que el re-ranking compare contra la primera variante reformulada y no contra la pregunta original.

