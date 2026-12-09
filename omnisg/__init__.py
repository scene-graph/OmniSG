"""OmniSG — Omni-modal Scene Graph platform.

>>> from omnisg import parse
>>> graph = parse("A young girl is feeding pigeons in the park.", model="mock")
>>> [n.label for n in graph.nodes]
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import yaml

from .core import planner, runner
from .core.context import PipelineContext
from .core.schema import SceneGraph

__version__ = "0.1.0"
__all__ = ["parse", "SceneGraph", "__version__"]


DEFAULT_CONFIG_PATH = "configs/config.yaml"


def _resolve_config(config: Union[dict, str, None]) -> dict:
    """dict = use as-is; str = yaml config path; None = load the default config file if present."""
    if isinstance(config, dict):
        return config
    path = config or (DEFAULT_CONFIG_PATH if Path(DEFAULT_CONFIG_PATH).exists() else None)
    if path is None:
        return {}
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def parse(
    source: str,
    *,
    model: Optional[str] = None,
    modality: Optional[str] = None,
    config: Union[dict, str, None] = None,
    on_step=None,
) -> SceneGraph:
    """Parse any-modality input into a SceneGraph.

    `source` is raw text or a file path; modality is auto-detected unless given.
    `model` is a name from the model registry (configs/models.yaml).
    `config`: a dict, a yaml path, or None (auto-loads configs/config.yaml).
    """
    config = _resolve_config(config)
    modality = modality or planner.detect_modality(source)
    text, source_file = None, None
    if modality == "text":
        if os.path.exists(source) and not os.path.isdir(source):
            source_file = source
            with open(source, encoding="utf-8") as f:
                text = f.read()
        else:
            text = source
    else:
        source_file = source

    ctx = PipelineContext(
        modality=modality,
        text=text,
        source_file=source_file,
        model=model,
        config=config,
    )
    # operator overrides are layered per modality (step ids may collide across text/image, e.g. 'ground')
    modality_config = config.get(modality) or {}
    pipeline_mode = (modality_config.get("pipeline_mode")
                     if modality in ("image", "video", "pointcloud", "rgbd") else None)
    steps = planner.plan(modality, (config.get("operators") or {}).get(modality),
                         pipeline_mode=pipeline_mode)
    ctx = runner.run(ctx, steps, on_step=on_step)
    assert ctx.graph is not None, "pipeline finished without producing a graph"
    return ctx.graph
