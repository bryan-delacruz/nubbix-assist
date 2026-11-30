"""Adaptador de prompts: carga los prompts versionados de prompts/*.yaml (puerto PromptRepository)."""

from pathlib import Path

import yaml

from src.domain.models import Prompt

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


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


class YamlPromptRepository:
    def __init__(self, prompts_dir: Path | None = None):
        self.prompts_dir = prompts_dir

    def load(self, name: str) -> Prompt:
        return load_prompt(name, self.prompts_dir)
