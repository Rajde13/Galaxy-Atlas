"""YAML experiment configs with inheritance and command-line overrides.

One YAML file describes one run. A config may name a parent with ``inherit: <relative path>``;
the child's keys are deep-merged over the parent's. Overrides such as ``train.lr=3e-4`` are
applied last, with values parsed as YAML (so ``true``, ``1e-3`` and ``[1, 2]`` work).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(p) for p in (*seen, path))
        raise ValueError(f"config inheritance loop: {chain}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent is None:
        return cfg
    return deep_merge(_load(path.parent / parent, (*seen, path)), cfg)


def set_by_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise KeyError(f"cannot set {dotted}: {k} is not a mapping")
    node[keys[-1]] = value


def get_by_dotted(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def parse_value(raw: str) -> Any:
    """YAML-parse an override value, also accepting ``3e-4`` (YAML 1.1 reads it as a string)."""
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def expand_seeds(cfg: dict) -> list[dict]:
    """One config per entry of ``seeds`` (e.g. the ablation's ``[0, 1, 2]``).

    Each copy gets its own ``seed`` (top level and ``train.seed``) and, when there is more than
    one, a ``_s<seed>`` name suffix, so every seed has its own checkpoints, W&B run and
    results file. Without ``seeds`` the config is returned unchanged.
    """
    seeds = cfg.get("seeds")
    if not seeds:
        return [cfg]
    out = []
    for s in seeds:
        c = copy.deepcopy(cfg)
        c.pop("seeds")
        c["seed"] = int(s)
        c.setdefault("train", {})["seed"] = int(s)
        if len(seeds) > 1:
            c["name"] = f"{cfg['name']}_s{s}"
        out.append(c)
    return out


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    cfg = _load(Path(path))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_by_dotted(cfg, key.strip(), parse_value(raw))
    cfg.setdefault("name", Path(path).stem)
    return cfg
