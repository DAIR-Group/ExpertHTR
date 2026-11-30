"""YAML configuration: `extends:` inheritance and `section.key=value` command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read(path: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    return raw if parent is None else _merge(_read(path.parent / parent), raw)


def _parse_value(raw: str) -> Any:
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:                        # YAML 1.1 reads "4e-6" as text
            return float(value)
        except ValueError:
            pass
    return value


def _override(cfg: Dict[str, Any], item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Overrides look like section.key=value, got {item!r}")
    dotted, raw = item.split("=", 1)
    *sections, key = dotted.split(".")
    node = cfg
    for section in sections:
        if not isinstance(node.get(section), dict):
            raise KeyError(f"Unknown config section in {item!r}")
        node = node[section]
    if key not in node:
        raise KeyError(f"Unknown config key in {item!r}")
    node[key] = _parse_value(raw)


def _check(cfg: Dict[str, Any]) -> None:
    """Only the combinations that would otherwise fail late or silently."""
    model, train = cfg["model"], cfg["train"]
    if model["family"] not in ("qwen3_5", "qwen3_5_hf", "qwen2_5_vl"):
        raise ValueError("model.family must be qwen3_5, qwen3_5_hf or qwen2_5_vl")
    if model["family"] == "qwen3_5" and not model["checkpoint"]:
        raise ValueError("model.family=qwen3_5 needs model.checkpoint (the stage-1 dense checkpoint)")
    if model["family"] != "qwen3_5" and not model["hf_dir"]:
        raise ValueError(f"model.family={model['family']} needs model.hf_dir")
    if train["lora"] and train["fp32_master"]:
        raise ValueError("With train.lora the backbone is frozen: set train.fp32_master=false")
    if train["scheduler_epochs"] < train["epochs"]:
        raise ValueError("train.scheduler_epochs must be >= train.epochs")


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    cfg = _read(Path(path).resolve())
    for item in overrides:
        _override(cfg, item)
    _check(cfg)
    return cfg


def save_config(cfg: Dict[str, Any], path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def resolve_path(value: str | Path) -> Path:
    """Relative paths in the configs are relative to the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path
