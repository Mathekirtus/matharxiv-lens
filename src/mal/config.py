"""Project path and YAML configuration utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Return repository root directory."""
    # src/mal/config.py -> parents[2] is repo root
    return Path(__file__).resolve().parents[2]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, resolving optional `base_config` inheritance."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = project_root() / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    base_ref = data.pop("base_config", None)
    if base_ref:
        base_cfg = load_yaml(base_ref)
        data = deep_merge(base_cfg, data)
    return data


def load_paths(path: str | Path | None = None) -> dict[str, Path]:
    """Load local paths from configs/paths.yaml (falling back to paths.example.yaml)."""
    root = project_root()
    if path is not None:
        cfg_path = Path(path)
    else:
        local = root / "configs" / "paths.yaml"
        cfg_path = local if local.exists() else (root / "configs" / "paths.example.yaml")
    raw = load_yaml(cfg_path)
    return {k: Path(v) for k, v in raw.items()}


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to project_root() if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (project_root() / p)
