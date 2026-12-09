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
    ".ply": "pointcloud", ".pcd": "pointcloud", ".npy": "pointcloud", ".npz": "pointcloud",
    ".zip": "rgbd",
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
            if {"color", "depth"} <= entries or "camera.json" in entries:
                return "rgbd"
            raise ValueError(f"cannot infer modality for directory: {source}")
        if Path(source).suffix.lower() in _EXT_TO_MODALITY:
            raise FileNotFoundError(f"input file does not exist: {source}")
        return "text"
    if Path(source).name == "camera.json":
        return "rgbd"
    ext = Path(source).suffix.lower()
    if ext in _EXT_TO_MODALITY:
        return _EXT_TO_MODALITY[ext]
    raise ValueError(f"cannot infer modality for {source!r}; specify modality explicitly")


def plan(modality: str, overrides: dict | None = None,
         pipeline_mode: str | None = None) -> list[dict]:
    """Return a modality's step list; overrides may replace step ops.

    Image/video/pointcloud modes use separate pipeline templates so their
    original routes remain selectable for direct comparisons.
    """
    if modality == "image" and pipeline_mode in (None, "triplet_first"):
        path = _PIPELINES_DIR / "image.yaml"
    elif modality == "image" and pipeline_mode == "node_first_pairwise":
        path = _PIPELINES_DIR / "image_node_first.yaml"
    elif modality == "image" and pipeline_mode == "direct":
        path = _PIPELINES_DIR / "image_direct.yaml"
    elif modality == "image":
        raise ValueError(f"unknown image pipeline_mode: {pipeline_mode!r}")
    elif modality == "video":
        if pipeline_mode in (None, "triplet_first"):
            path = _PIPELINES_DIR / "video.yaml"
        elif pipeline_mode == "node_first":
            path = _PIPELINES_DIR / "video_node_first.yaml"
        elif pipeline_mode == "direct":
            path = _PIPELINES_DIR / "video_direct.yaml"
        else:
            raise ValueError(f"unknown video pipeline_mode: {pipeline_mode!r}")
    elif modality == "pointcloud":
        if pipeline_mode in (None, "original"):
            path = _PIPELINES_DIR / "pointcloud.yaml"
        elif pipeline_mode == "node_first":
            path = _PIPELINES_DIR / "pointcloud_node_first.yaml"
        elif pipeline_mode == "direct":
            path = _PIPELINES_DIR / "pointcloud_direct.yaml"
        else:
            raise ValueError(f"unknown pointcloud pipeline_mode: {pipeline_mode!r}")
    elif modality == "rgbd":
        if pipeline_mode in (None, "original"):
            path = _PIPELINES_DIR / "rgbd.yaml"
        elif pipeline_mode == "node_first":
            path = _PIPELINES_DIR / "rgbd_node_first.yaml"
        else:
            raise ValueError(f"unknown rgbd pipeline_mode: {pipeline_mode!r}")
    else:
        if pipeline_mode is not None:
            raise ValueError(
                "pipeline_mode is only supported for image/video/pointcloud/rgbd modalities"
            )
        path = _PIPELINES_DIR / f"{modality}.yaml"
    if not path.exists():
        raise NotImplementedError(f"no pipeline template for modality {modality!r} yet")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = spec["steps"]
    for step in steps:
        if overrides and step["id"] in overrides:
            step["op"] = overrides[step["id"]]
    return steps
