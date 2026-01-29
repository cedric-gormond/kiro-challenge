"""Functional prompt management using YAML configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class Prompt:
    """Immutable prompt template with metadata and parameters."""

    name: str
    version: str
    description: str
    system: str
    user_template: str
    parameters: Dict[str, Any]

    def format(self, **kwargs) -> str:
        """Format user template with variables."""
        return self.user_template.format(**kwargs)

    def get_full_prompt(self, **kwargs) -> tuple[str, str]:
        """Get system and formatted user prompts separately."""
        return self.system, self.format(**kwargs)

    def __repr__(self) -> str:
        return f"Prompt(name={self.name}, version={self.version})"


def load_prompts(config_path: Optional[Path] = None) -> Dict[str, Prompt]:
    """Load all prompts from YAML configuration file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "prompts" / "prompts.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Prompt config not found: {config_path}\nExpected location: config/prompts.yaml"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not config or "prompts" not in config:
        raise ValueError(f"Invalid prompt config: missing 'prompts' key in {config_path}")

    prompts = {}
    for name, data in config.get("prompts", {}).items():
        try:
            prompts[name] = Prompt(
                name=name,
                version=data.get("version", "1.0"),
                description=data.get("description", ""),
                system=data.get("system", "").strip(),
                user_template=data.get("user_template", "").strip(),
                parameters=data.get("parameters", {}),
            )
        except Exception as e:
            raise ValueError(f"Error loading prompt '{name}' from {config_path}: {e}")

    return prompts


def get_prompt(prompts: Dict[str, Prompt], name: str) -> Prompt:
    """Get prompt by name."""
    if name not in prompts:
        available = ", ".join(prompts.keys())
        raise KeyError(f"Prompt '{name}' not found. Available prompts: {available}")
    return prompts[name]


def list_prompt_names(prompts: Dict[str, Prompt]) -> List[str]:
    """List all available prompt names."""
    return list(prompts.keys())


def list_prompts_detailed(prompts: Dict[str, Prompt]) -> List[Dict[str, Any]]:
    """Get detailed information about all prompts."""
    return [
        {
            "name": prompt.name,
            "version": prompt.version,
            "description": prompt.description,
            "temperature": prompt.parameters.get("temperature", "N/A"),
            "max_tokens": prompt.parameters.get("max_tokens", "N/A"),
        }
        for prompt in prompts.values()
    ]
