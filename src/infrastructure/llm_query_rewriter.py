"""Adaptador de reformulación con un LLM (puerto QueryRewriter). Extra credit: multi-query.

Si el LLM falla o no devuelve el JSON pedido, se busca solo con la pregunta original: la
reformulación es una mejora opcional y nunca debe romper una consulta.
"""

from pydantic import BaseModel, Field, ValidationError

from src.domain.errors import LLMError
from src.domain.models import Prompt, RewriteResult
from src.domain.ports import LLMProvider
from src.domain.rules import extract_json

MAX_VARIANTS = 3


class Variants(BaseModel):
    queries: list[str] = Field(min_length=1)


class LLMQueryRewriter:
    def __init__(self, llm: LLMProvider, prompt: Prompt):
        self.llm = llm
        self.prompt = prompt

    def rewrite(self, question: str) -> RewriteResult:
        try:
            reply = self.llm.complete(self.prompt.system, self.prompt.user.format(question=question), self.prompt.max_tokens)
        except LLMError:
            return RewriteResult(queries=[question])
        try:
            variants = Variants.model_validate_json(extract_json(reply.text)).queries
        except ValidationError:
            variants = []
        unique = [question]
        for variant in (v.strip() for v in variants):
            if variant and variant.lower() not in {q.lower() for q in unique}:
                unique.append(variant)
        return RewriteResult(queries=unique[:MAX_VARIANTS + 1], input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
