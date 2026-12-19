"""UI mínima de Nubbix Assist con Streamlit (extra credit): pregunta, respuesta y citas navegables.

Uso:
    streamlit run src/interfaces/streamlit_app.py

Es otra interfaz sobre los mismos casos de uso: pide AnswerQuestion al Container, igual que la
CLI. No toca el dominio ni la aplicación. Cada cita [id] de la respuesta es un link al chunk
citado, y cada chunk muestra su documento de origen con el fragmento resaltado.
"""

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # streamlit ejecuta el archivo como script: hace falta la raíz del repo
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ingest.chunking import STRATEGIES  # noqa: E402
from src.application.retrieval import DEFAULT_TOP_K, MODES  # noqa: E402
from src.domain.rules import CITATION  # noqa: E402
from src.infrastructure.corpus_files import load_corpus  # noqa: E402
from src.interfaces.container import Container  # noqa: E402

EXAMPLES = [
    "¿Cuántos días me corresponden por casamiento?",
    "¿Cuánta plata me dan por mes para pagar internet en casa?",
    "Si me roban la notebook en un viaje de trabajo, ¿qué hago y puedo pedir reintegro?",
    "¿Nubbix tiene estacionamiento para empleados?",
]


def anchor(chunk_id: str) -> str:
    return "chunk-" + re.sub(r"[^a-z0-9]+", "-", chunk_id.lower()).strip("-")


def link_citations(answer: str, cited: set[str]) -> str:
    """Convierte cada [id] citado en un link al chunk de más abajo."""
    def replace(match: re.Match) -> str:
        chunk_id = match.group(1)
        return f"[{chunk_id}](#{anchor(chunk_id)})" if chunk_id in cited else match.group(0)

    return CITATION.sub(replace, answer)


def highlight(document: str, fragment: str) -> str:
    """El documento completo en HTML, con el fragmento del chunk resaltado."""
    body = fragment.split("\n", 1)[1] if fragment.startswith("#") else fragment  # sin el prefijo de título
    text = html.escape(document)
    target = html.escape(body.strip())
    if target and target in text:
        text = text.replace(target, f"<mark>{target}</mark>", 1)
    return f"<div style='white-space:pre-wrap;font-size:0.9rem'>{text}</div>"


@st.cache_resource
def container() -> Container:
    return Container()


@st.cache_resource
def answerer(strategy: str, rewrite: bool = False, rerank: bool = False):
    return container().answer_question(strategy, metrics=container().metrics(), rewrite=rewrite, rerank=rerank)


@st.cache_data
def corpus() -> dict[str, str]:
    return load_corpus()


def main() -> None:
    st.set_page_config(page_title="Nubbix Assist", layout="centered")
    st.title("Nubbix Assist")
    st.caption("Preguntas sobre las políticas de HR, el manual de IT y los procesos de Finance. Cada respuesta cita la documentación.")

    with st.sidebar:
        st.header("Búsqueda")
        strategy = st.selectbox("Estrategia de chunking", STRATEGIES, index=STRATEGIES.index("headings"))
        mode = st.selectbox("Modo", MODES, index=0, help="hybrid combina BM25 y búsqueda vectorial con RRF")
        top_k = st.slider("Chunks que recibe el LLM", 1, 8, DEFAULT_TOP_K)
        rewrite = st.toggle("Reformular la pregunta (multi-query)", value=False, help="Extra credit: genera variantes de la pregunta y fusiona sus resultados")
        rerank = st.toggle("Re-ranking con cross-encoder", value=False, help="Extra credit: reordena los candidatos con un modelo local")
        st.caption("Ejemplos")
        for example in EXAMPLES:
            if st.button(example, use_container_width=True):
                st.session_state["question"] = example

    question = st.text_input("Tu pregunta", key="question", placeholder="Ej.: ¿Con cuánta anticipación pido las vacaciones?")
    if not question:
        st.info("Escribe una pregunta o elige un ejemplo en la barra lateral.")
        return

    try:
        answer = answerer(strategy, rewrite, rerank)
    except (ValueError, RuntimeError) as error:
        st.error(f"No se pudo preparar el asistente: {error}")
        return

    with st.spinner("Buscando en la documentación..."):
        result = answer(question, mode=mode, top_k=top_k)

    if result.status not in ("ok", "no_answer"):
        st.error(f"No se pudo responder ({result.status}): {result.error}")
        return

    cited_ids = {ref.chunk_id for ref in result.response.chunks_related}
    st.subheader("Respuesta")
    st.markdown(link_citations(result.response.system_answer, cited_ids))
    st.caption(f"{result.latency_s:.1f} s · {result.input_tokens + result.output_tokens} tokens de LLM · estado: {result.status}")
    if result.dropped_citations:
        st.warning("Se descartaron citas a chunks que el modelo no recibió: " + ", ".join(result.dropped_citations))

    if result.response.chunks_related:
        st.subheader("Fuentes citadas")
        for ref in result.response.chunks_related:
            st.markdown(f"<div id='{anchor(ref.chunk_id)}'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(f"**{ref.chunk_id}** · {ref.source} › {ref.section} · score {ref.score}")
                st.text(ref.content)
                with st.expander(f"Ver {ref.source} completo"):
                    full_doc = corpus().get(ref.source)
                    if full_doc:
                        st.markdown(highlight(full_doc, ref.content), unsafe_allow_html=True)
                    else:
                        st.info("El documento original ya no está disponible en data/corpus/.")

    others = [item for item in result.retrieved if item.chunk.chunk_id not in cited_ids]
    if others:
        with st.expander(f"Chunks recuperados que no se citaron ({len(others)})"):
            for item in others:
                st.markdown(
                    f"**{item.chunk.chunk_id}** · {item.chunk.section} · score {item.score} · "
                    f"posición vectorial {item.vector_rank or '-'} · léxica {item.lexical_rank or '-'}"
                )


if __name__ == "__main__":  # streamlit ejecuta el archivo como __main__
    main()
