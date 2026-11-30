"""Crea el proveedor de LLM pedido, a partir de su nombre y la configuración."""

from src.domain.ports import LLMProvider
from src.infrastructure.config import Settings
from src.infrastructure.llm.anthropic_provider import AnthropicProvider
from src.infrastructure.llm.gemini_provider import GeminiProvider
from src.infrastructure.llm.openai_provider import OpenAIProvider


def build_provider(name: str, settings: Settings) -> LLMProvider:
    if name == "gemini":
        return GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if name == "anthropic":
        return AnthropicProvider(api_key=settings.anthropic_api_key, model=settings.anthropic_model)
    if name == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            reasoning_effort=settings.openai_reasoning_effort,
        )
    raise ValueError(f"Proveedor desconocido: {name}")
