"""Operator registry: pipelines are YAML DAGs whose steps name registered ops."""
from __future__ import annotations

from typing import Callable

from .context import PipelineContext

Operator = Callable[[PipelineContext], PipelineContext]

_OPERATORS: dict[str, Operator] = {}


def register(name: str) -> Callable[[Operator], Operator]:
    def deco(fn: Operator) -> Operator:
        if name in _OPERATORS:
            raise ValueError(f"operator already registered: {name}")
        _OPERATORS[name] = fn
        return fn

    return deco


def get_operator(name: str) -> Operator:
    # Import operator modules lazily so registration happens on first use.
    # Python's import lock also waits for registration in concurrent API jobs.
    from .. import operators  # noqa: F401  (side-effect: registers ops)
    if name not in _OPERATORS:
        raise KeyError(f"unknown operator: {name!r} (registered: {sorted(_OPERATORS)})")
    return _OPERATORS[name]
