from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return str(Path(value).expanduser()) if value.startswith("~") else value
    return value


def _load_yaml(config_path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    if config_path in stack:
        chain = " -> ".join(str(path) for path in (*stack, config_path))
        raise ValueError(f"Circular config inheritance: {chain}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise TypeError(f"Config root must be a mapping: {config_path}")

    parent = config.pop("extends", None)
    if parent is None:
        return config

    parent_path = (config_path.parent / str(parent)).resolve()
    if not parent_path.is_file():
        raise FileNotFoundError(f"Missing base config: {parent_path}")
    return _merge(_load_yaml(parent_path, (*stack, config_path)), config)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = _expand(_load_yaml(config_path, ()))
    config["_config_path"] = str(config_path)
    return config
