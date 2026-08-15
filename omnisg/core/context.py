"""Pipeline execution context: operators read and accumulate state here."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .schema import SceneGraph


@dataclass
class StepRecord:
    id: str
    op: str
    status: str = "pending"  # pending | running | done | error
    summary: Optional[str] = None  # one-line, shown in the web progress view
    output: Any = None  # intermediate artifact, JSON-serializable
    error: Optional[str] = None


@dataclass
class PipelineContext:
    modality: str
    text: Optional[str] = None  # source text (text modality)
    source_file: Optional[str] = None  # input path (file modalities)
    model: Optional[str] = None  # model registry name; None = registry default
    config: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)  # operator scratch space
    steps: list[StepRecord] = field(default_factory=list)
    graph: Optional[SceneGraph] = None  # final product
