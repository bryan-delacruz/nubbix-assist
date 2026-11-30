# Uso de IA en el desarrollo

El proyecto se construyó con **Claude Code** (Anthropic) como asistente de programación, en la misma conversación que el Proyecto Integrador del M1. Este archivo resume los prompts principales, qué decidieron y qué se corrigió con datos.

## Prompts principales y qué decidieron

| Prompt (resumido) | Qué salió de ahí |
|---|---|
| Se compartieron las 5 páginas de la consigna y se pidió revisar si continuar el M1 o empezar de nuevo | Repo nuevo con la estructura que pide la consigna (`ingest/`, `src/`, `evals/`), reutilizando del M1 los proveedores LLM, la configuración, los precios y el formato de métricas |
| "Itera hasta terminar y entrégame la versión final; al término haremos un code review" | Desarrollo por commits chicos, cada uno verificado con comandos reales antes de seguir |
| Code review del proyecto terminado, y después "apliquemos SOLID y Clean Architecture, respetando las reglas del proyecto" | 8 correcciones del review y una refactorización en capas dentro de `src/` (dominio, aplicación, infraestructura, interfaces), sin cambiar comandos, carpetas pedidas ni el contrato JSON. Un test verifica la regla de dependencias |
| "Apliquemos todas [las extra credits] 1 x 1 hasta terminar" | UI con Streamlit, multi-query y re-ranking con cross-encoder, cada uno detrás de un puerto y medido con `python -m evals.runner --extras`. Se sumaron 8 preguntas mal formuladas para que la reformulación tuviera algo que medir |
| Usar los modelos más baratos, verificando antes de decidir (criterio heredado del M1) | Se verificó en la página oficial el precio de `text-embedding-3-small` ($0,02 por millón de tokens) antes de elegirlo |

## Lo que se decidió con datos y no por intuición

- **Estrategia de chunking:** `headings` se eligió por recall, MRR y groundedness medidos con el mismo dataset y el mismo `top_k`.
- **Peso de la búsqueda léxica:** se compararon 3 pesos de RRF (1; 0,5; 0,25) y se eligió 0,5 por MRR. El README aclara que se ajustó con el mismo dataset que se reporta.
- **Búsqueda híbrida contra vectorial:** los evals mostraron que en este corpus la vectorial sola tiene mejor recall. Se documentó tal cual en lugar de ocultarlo.

## Lo que la IA hizo mal y se corrigió al medir

- **El juez marcaba respuestas correctas como "sin fundamento":** en la primera corrida, 4 respuestas figuraban como `not_grounded`. Al leer el detalle, eran errores del juez (Haiku cortaba el JSON a los 500 tokens o devolvía texto vacío), no del asistente. Se subió el límite, se agregó un reintento y esos casos ahora se reportan como `judge_errors`, fuera del promedio.
- **Los tests escribían en las métricas reales:** `ask()` fijaba la ruta de `data/metrics.jsonl` al definirse, así que redirigirla en los tests no tenía efecto. Se detectó revisando el archivo, se corrigió y se borraron las 12 líneas falsas.
- **El dataset no tenía el caso que justifica la búsqueda léxica:** la primera versión no tenía preguntas con términos exactos (canales de Slack, plataformas, roles). Se agregaron 6 preguntas `exact_term` antes de decidir el peso de la fusión.
- **`--retrieval-only` borraba los resultados de generación:** sobrescribía `evals/results/*.json`. Se detectó durante la refactorización y ahora guarda en archivos `*_retrieval.json` aparte.
- **Una corrección del review perdía texto:** el primer arreglo del chunking fijo para palabras largas saltaba una URL entera. Lo detectó el test nuevo y se reescribió la regla.
- **El primer chunk de `fixed` no tenía sección:** la ventana empezaba en el salto de línea anterior al primer `##`. Se vio leyendo los chunks, como recomienda la guía, antes de indexar.

## Quién decidió qué

| Decisión | Quién |
|---|---|
| Repo nuevo para el M2 y reutilizar piezas del M1 | El usuario, con la recomendación de la IA |
| Modelo de embeddings y de respuesta | La IA, con precios verificados en las páginas oficiales |
| Preguntas del golden dataset y su evidencia | Propuestas por la IA; cada frase de evidencia se verifica contra el corpus con `evals/label.py`. Sin una segunda revisión humana independiente |
| Estrategia de chunking y peso de la fusión | Los números de los evals |
| El código | Escrito por la IA y verificado con evals, tests y consultas reales |
