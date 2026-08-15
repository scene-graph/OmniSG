"""Modality detection + pipeline template loading (OmniSG-Design.md §3.2–3.3)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

_PIPELINES_DIR = Path(__file__).resolve().parent.parent / "pipelines"

_EXT_TO_MODALITY = {
    ".txt": "text", ".md": "text",
    ".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image", ".bmp": "image",
    ".mp4": "video", ".mov": "video", ".avi": "video", ".mkv": "video",
    ".ply": "pointcloud", ".pcd": "pointcloud", ".las": "pointcloud", ".npy": "pointcloud",
}


def detect_modality(source: str, *, is_path: bool | None = None) -> str:
    """`source` is either raw text or a filesystem path.

    is_path=None auto-detects: an existing path wins, otherwise treat as text.
    """
    if is_path is None:
        is_path = os.path.exists(source) and not os.path.isdir(source)
    if not is_path:
        if os.path.isdir(source):
            # RGB-D convention: directory containing color/ + depth/
            entries = set(os.listdir(source))
            if {"color", "depth"} <= entries:
                return "rgbd"
            raise ValueError(f"cannot infer modality for directory: {source}")
        return "text"
    ext = Path(source).suffix.lower()
    if ext in _EXT_TO_MODALITY:
        return _EXT_TO_MODALITY[ext]
    raise ValueError(f"cannot infer modality for {source!r}; specify modality explicitly")


def plan(modality: str, overrides: dict | None = None) -> list[dict]:
    """Return the step list for a modality; overrides may replace step ops."""
    path = _PIPELINES_DIR / f"{modality}.yaml"
    if not path.exists():
        raise NotImplementedError(f"no pipeline template for modality {modality!r} yet")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = spec["steps"]
    for step in steps:
        if overrides and step["id"] in overrides:
            step["op"] = overrides[step["id"]]
    return steps
