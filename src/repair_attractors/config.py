from __future__ import annotations

from pathlib import Path

import yaml

from .paths import CONFIGS


def load_models_config(path: Path = CONFIGS / "models.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def model_entry(model_key: str, config_path: Path = CONFIGS / "models.yaml") -> dict:
    cfg = load_models_config(config_path)
    if model_key not in cfg["models"]:
        raise KeyError(f"Unknown model key {model_key}. Available: {sorted(cfg['models'])}")
    return cfg["models"][model_key]
