"""Adaptador de embeddings con la API de OpenAI. Implementa el puerto Embedder."""

import openai

from src.domain.errors import LLMError, describe_status
from src.domain.models import EmbeddingResult

OPENAI_API_URL = "https://api.openai.com/v1"
TIMEOUT_S = 30.0
MAX_RETRIES = 2
BATCH_SIZE = 100  # textos por request; el corpus completo entra en uno


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, api_key: str | None, model: str):
        if not api_key:
            raise ValueError("Falta OPENAI_API_KEY en el archivo .env: se usa para los embeddings")
        self.model = model
        self.client = openai.OpenAI(api_key=api_key, base_url=OPENAI_API_URL, timeout=TIMEOUT_S, max_retries=MAX_RETRIES)

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors, tokens = [], 0
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
            except openai.APIStatusError as error:
                raise LLMError(self.name, f"{describe_status(error.status_code)} (HTTP {error.status_code})") from error
            except openai.APIConnectionError as error:
                raise LLMError(self.name, f"No se pudo conectar con la API: {type(error).__name__}") from error
            # La API devuelve los vectores en el mismo orden que los textos; se ordena por index por seguridad.
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
            tokens += response.usage.prompt_tokens if response.usage else 0
        return EmbeddingResult(vectors=vectors, tokens=tokens)
