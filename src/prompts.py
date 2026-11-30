"""Carga de prompts versionados en prompts/*.yaml."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    description: str
    max_tokens: int
    system: str
    user: str
    refusal: str | None = None


def load_prompt(name: str, prompts_dir: Path | None = None) -> Prompt:
    """Lee prompts/<name>.yaml. Solo acepta nombres simples (sin rutas)."""
    folder = prompts_dir or PROMPTS_DIR
    path = folder / f"{name}.yaml"
    if not name.isidentifier() or not path.is_file():
        raise ValueError(f"No existe el prompt '{name}' en {folder}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    prompt = Prompt.model_validate(data)
    if prompt.refusal:  # la frase de rechazo se escribe una sola vez, en el campo refusal
        prompt = prompt.model_copy(update={"system": prompt.system.replace("{refusal}", prompt.refusal)})
    return prompt
