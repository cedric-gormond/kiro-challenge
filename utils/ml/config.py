"""Utils file for config."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML config with pipeline constants."""
    with path.open("r") as f:
        return yaml.safe_load(f)
