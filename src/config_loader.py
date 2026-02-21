"""
Mirage Config Loader
Loads and validates industry YAML configuration files.
"""

import yaml
import os
from pathlib import Path
from typing import Optional
from .models import GenerationConfig


CONFIGS_DIR = Path(__file__).parent.parent / "configs"


def load_config(industry: str, config_path: Optional[str] = None) -> GenerationConfig:
    """
    Load a GenerationConfig from a YAML file.

    Args:
        industry: Industry slug (e.g. 'music_streaming', 'ecommerce')
        config_path: Optional explicit path to a config YAML file.

    Returns:
        Validated GenerationConfig instance.
    """
    if config_path:
        path = Path(config_path)
    else:
        path = CONFIGS_DIR / f"{industry}.yaml"

    if not path.exists():
        available = list_available_industries()
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Available industries: {available}"
        )

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    # Flatten subtaxonomy into taxonomy section for easy access
    if "subtaxonomy" in raw.get("taxonomy", {}):
        subtaxonomy = raw["taxonomy"].pop("subtaxonomy", {})
        raw["subtaxonomy"] = subtaxonomy

    # Normalize taxonomy: can be a list or dict
    taxonomy = raw.get("taxonomy", {})
    if isinstance(taxonomy, list):
        raw["taxonomy"] = {"roots": taxonomy}

    return GenerationConfig(**raw)


def list_available_industries() -> list[str]:
    """Return slugs of all available industry configs."""
    if not CONFIGS_DIR.exists():
        return []
    return [p.stem for p in CONFIGS_DIR.glob("*.yaml")]


def load_all_configs() -> dict[str, GenerationConfig]:
    """Load all available industry configs."""
    return {industry: load_config(industry) for industry in list_available_industries()}
