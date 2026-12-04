"""Configuration loading: default YAML + override YAMLs + ``--set key.sub=value`` CLI overrides."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.utils import resolve_path


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_value(text: str) -> Any:
    """Parse a CLI value with YAML rules (numbers, bools, lists, null)."""
    return yaml.safe_load(text)


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    """Set ``cfg['a']['b'] = value`` for ``dotted = 'a.b'``, creating dicts as needed."""
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file; a top-level ``_base: <file>`` key inherits from another YAML
    (resolved relative to this file's folder)."""
    path = resolve_path(path)
    with open(path, "r") as fh:
        data = yaml.safe_load(fh) or {}
    base = data.pop("_base", None)
    if base:
        data = deep_merge(load_yaml(path.parent / base), data)
    return data


def load_config(path: str | Path = "configs/default.yaml",
                overrides: Iterable[str | Path] | None = None,
                sets: Iterable[str] | None = None) -> dict:
    """Load the base config, apply override YAMLs in order, then ``key=value`` sets."""
    cfg = load_yaml(path)
    cfg["_sources"] = {"config": str(path), "overrides": [str(o) for o in (overrides or [])]}
    for ov in overrides or []:
        cfg = deep_merge(cfg, load_yaml(ov))
    for item in sets or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        set_by_path(cfg, key.strip(), _parse_value(value))
    cfg["_sources"]["sets"] = list(sets or [])
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the standard --config / --override / --set arguments."""
    parser.add_argument("--config", default="configs/default.yaml", help="Base YAML config")
    parser.add_argument("--override", action="append", default=[],
                        help="Override YAML (repeatable, applied in order)")
    parser.add_argument("--set", action="append", default=[], dest="sets",
                        help="Inline override key.sub=value (repeatable)")
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    return load_config(args.config, args.override, args.sets)
