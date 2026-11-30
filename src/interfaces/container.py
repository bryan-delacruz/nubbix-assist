"""Composition root: el único lugar que conoce las clases concretas y arma las piezas.

Las interfaces (CLI de consulta, ingesta y evals) piden aquí un caso de uso ya armado. Los casos
de uso reciben sus dependencias por parámetro y nunca crean un cliente de OpenAI o de Chroma.
"""

from pathlib import Path

from src.application.answer_question import AnswerQuestion
from src.application.ingest_corpus import IngestCorpus
from src.application.retrieval import HybridRetriever
from src.domain.ports import Embedder, LLMProvider, MetricsRecorder
from src.infrastructure.bm25_index import BM25Index
from src.infrastructure.chroma_index import ChromaIndex
from src.infrastructure.config import Settings, load_settings
from src.infrastructure.cross_encoder_reranker import CrossEncoderReranker
from src.infrastructure.jsonl_metrics import JsonlMetricsRecorder
from src.infrastructure.llm.factory import build_provider
from src.infrastructure.llm_query_rewriter import LLMQueryRewriter
from src.infrastructure.openai_embedder import OpenAIEmbedder
from src.infrastructure.yaml_prompts import YamlPromptRepository


class Container:
    def __init__(self, settings: Settings | None = None, index_dir: Path | None = None):
        self.settings = settings or load_settings()
        self.index_dir = index_dir
        self.prompts = YamlPromptRepository()
        self._embedder: Embedder | None = None
        self._reranker: CrossEncoderReranker | None = None

    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = OpenAIEmbedder(self.settings.openai_api_key, self.settings.embedding_model)
        return self._embedder

    def llm(self, provider: str | None = None) -> LLMProvider:
        return build_provider(provider or self.settings.default_provider, self.settings)

    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:  # el modelo pesa: se comparte entre retrievers
            self._reranker = CrossEncoderReranker(self.settings.rerank_model)
        return self._reranker

    def retriever(self, strategy: str, rewrite: bool = False, rerank: bool = False, provider: str | None = None) -> HybridRetriever:
        index = ChromaIndex(strategy, self.index_dir)
        chunks = index.chunks()
        rewriter = LLMQueryRewriter(self.llm(provider), self.prompts.load("rewrite")) if rewrite else None
        return HybridRetriever(
            strategy, self.embedder(), index, BM25Index(chunks), chunks,
            rewriter=rewriter, reranker=self.reranker() if rerank else None,
        )

    def answer_question(
        self, strategy: str, provider: str | None = None, metrics: MetricsRecorder | None = None,
        rewrite: bool = False, rerank: bool = False,
    ) -> AnswerQuestion:
        retriever = self.retriever(strategy, rewrite, rerank, provider)
        return AnswerQuestion(retriever, self.llm(provider), self.prompts.load("answer"), metrics)

    def metrics(self) -> MetricsRecorder:
        return JsonlMetricsRecorder()

    def ingest_corpus(self, strategy: str) -> IngestCorpus:
        return IngestCorpus(self.embedder(), ChromaIndex(strategy, self.index_dir))
