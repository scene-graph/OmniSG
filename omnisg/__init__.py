"""OmniSG — Omni-modal Scene Graph platform.

>>> from omnisg import parse
>>> graph = parse("A young girl is feeding pigeons in the park.", model="mock")
>>> [n.label for n in graph.nodes]
"""
from __future__ import annotations

import copy
import os
import sys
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


def _sam3_ready(checkpoint_dir: Optional[str]) -> bool:
    return (Path(checkpoint_dir or "checkpoints/sam3") / "config.json").exists()


def _has_triangle_faces(source: Optional[str]) -> bool:
    """True if the 3D input is a mesh (.ply with a non-empty face element); header only."""
    if not source or Path(source).suffix.lower() != ".ply" or not Path(source).is_file():
        return False
    with open(source, "rb") as f:
        for _ in range(200):
            line = f.readline()
            if not line or line.strip() == b"end_header":
                break
            parts = line.split()
            if len(parts) == 3 and parts[0] == b"element" and parts[1] == b"face":
                return int(parts[2]) > 0
    return False


def _prepare_config(config: dict, modality: str, model: Optional[str],
                    source: Optional[str] = None) -> tuple[dict, list[str]]:
    """Runtime defaults shared by the CLI and the SDK (the web demo applies the same choices).

    * 3D / RGB-D Node-first: when the config names ``pointcloud.node_first_config`` (as
      ``configs/config.yaml`` does), the run uses that file, which holds the 3D main-pipeline
      settings of the web demo and the paper.
      3D Node-first needs a triangle mesh and the SAM 3 weights; otherwise the ``original``
      3D pipeline of the same config runs instead.
    * SAM 3 grounding of images and video keyframes falls back to VLM boxes when the SAM 3
      weights are not installed, or when the offline ``mock`` model is used.
    """
    notes: list[str] = []
    cfg = config
    if modality in ("pointcloud", "rgbd"):
        mode = (cfg.get(modality) or {}).get("pipeline_mode")
        ref = (cfg.get("pointcloud") or {}).get("node_first_config")
        if mode == "node_first" and ref:
            if not Path(ref).exists():
                raise FileNotFoundError(f"pointcloud.node_first_config not found: {ref}")
            main = yaml.safe_load(Path(ref).read_text(encoding="utf-8")) or {}
            reason = None
            if modality == "pointcloud" and source is not None and not _has_triangle_faces(source):
                reason = "the input has no triangle faces (Node-first needs a mesh)"
            elif not _sam3_ready((main.get("sam3") or {}).get("checkpoint_dir")):
                reason = "SAM 3 weights not found (run: omnisg models download sam3)"
            if reason:
                cfg = copy.deepcopy(cfg)
                cfg[modality]["pipeline_mode"] = "original"
                notes.append(f"3D Node-first not available, using the original 3D pipeline: {reason}")
            else:
                main.setdefault("pointcloud", {})
                if modality == "rgbd":
                    # TSDF mesh has vertex colours only (no UV texture)
                    main["rgbd"] = {**(cfg.get("rgbd") or {}), "pipeline_mode": "node_first"}
                    main["pointcloud"]["renderer"] = "legacy"
                else:
                    main["pointcloud"]["renderer"] = "auto"  # textured UV mesh when available
                cfg = main
    if modality in ("image", "video"):
        image_cfg = (cfg.get("image") or {})
        node = image_cfg.get("node_first") or {}
        sam3_image = node.get("sam3_grounding") or {}
        sam3_video = ((cfg.get("video") or {}).get("sam3_grounding") or {}) if modality == "video" else {}
        node_first = (image_cfg.get("pipeline_mode") == "node_first_pairwise" if modality == "image"
                      else (cfg.get("video") or {}).get("pipeline_mode", "node_first") == "node_first")
        enabled = {**sam3_image, **sam3_video}.get("enabled", False)
        if node_first and enabled:
            reason = None
            try:
                from .llm.client import resolve_model
                if resolve_model(model).get("provider") == "mock":
                    reason = "the offline mock model is used"
            except Exception:
                pass
            if reason is None and not _sam3_ready({**sam3_image, **sam3_video}.get("checkpoint_dir")):
                reason = "SAM 3 weights not found (run: omnisg models download sam3)"
            if reason:
                cfg = copy.deepcopy(cfg)
                cfg.setdefault("image", {}).setdefault("node_first", {}).setdefault(
                    "sam3_grounding", {})["enabled"] = False
                if modality == "video":
                    cfg.setdefault("video", {}).setdefault("sam3_grounding", {})["enabled"] = False
                notes.append(f"SAM 3 grounding off, using VLM boxes: {reason}")
    return cfg, notes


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
    config, notes = _prepare_config(config, modality, model, source)
    for note in notes:
        print(f"[omnisg] {note}", file=sys.stderr)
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
