"""Close-up virtual views for spatial regions of a textured 3D mesh.

This module only consumes mesh geometry and its UV texture.  It deliberately
does not read captured RGB frames, depth maps, or dataset camera poses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .textured_renderer import TexturedMesh, render_textured_mesh_view


@dataclass(frozen=True)
class LocalView:
    panel_id: str
    rgb: np.ndarray
    index_map: np.ndarray
    depth: np.ndarray
    face_map: np.ndarray
    camera_position: np.ndarray
    target: np.ndarray
    azimuth_deg: float
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    candidate_scores: tuple[dict, ...]


def _camera_position(target: np.ndarray, distance: float, azimuth_deg: float,
                     elevation_deg: float) -> np.ndarray:
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    direction = np.array([
        math.cos(azimuth) * math.cos(elevation),
        math.sin(azimuth) * math.cos(elevation),
        math.sin(elevation),
    ], dtype=np.float32)
    return np.asarray(target, dtype=np.float32) + float(distance) * direction


def _projected_fill(corners: np.ndarray, camera: np.ndarray, target: np.ndarray,
                    fov_deg: float) -> float:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(camera, dtype=np.float64)
    forward /= np.linalg.norm(forward) + 1e-12
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, forward)
    relative = np.asarray(corners, dtype=np.float64) - camera
    depth = relative @ forward
    if np.any(depth <= 1e-5):
        return float("inf")
    tangent = math.tan(math.radians(fov_deg) / 2.0)
    horizontal = (relative @ right) / depth
    vertical = (relative @ up) / depth
    return float(max(np.ptp(horizontal), np.ptp(vertical)) / (2.0 * tangent))


def _fit_distance(bounds_min: np.ndarray, bounds_max: np.ndarray, target: np.ndarray,
                  azimuth_deg: float, elevation_deg: float, fov_deg: float,
                  target_fill: float) -> float:
    corners = np.array([
        [x, y, z]
        for x in (bounds_min[0], bounds_max[0])
        for y in (bounds_min[1], bounds_max[1])
        for z in (bounds_min[2], bounds_max[2])
    ], dtype=np.float32)
    diagonal = max(float(np.linalg.norm(bounds_max - bounds_min)), 1e-2)
    low, high = 0.08 * diagonal, 12.0 * diagonal
    target_fill = min(0.95, max(0.20, float(target_fill)))
    for _ in range(30):
        middle = (low + high) / 2.0
        camera = _camera_position(target, middle, azimuth_deg, elevation_deg)
        if _projected_fill(corners, camera, target, fov_deg) > target_fill:
            low = middle
        else:
            high = middle
    return high


def spatial_quadrants(vertices: np.ndarray, overlap: float = 0.15) -> list[dict]:
    """Return A/B/C/D XY regions, using robust bounds to ignore stray points."""
    vertices = np.asarray(vertices, dtype=np.float32)
    robust_min = np.quantile(vertices, 0.01, axis=0)
    robust_max = np.quantile(vertices, 0.99, axis=0)
    middle = (robust_min + robust_max) / 2.0
    expand_x = (robust_max[0] - robust_min[0]) * 0.5 * max(0.0, overlap)
    expand_y = (robust_max[1] - robust_min[1]) * 0.5 * max(0.0, overlap)
    # Mosaic order follows a map: high Y is the top row.
    definitions = (
        ("A", robust_min[0], middle[0], middle[1], robust_max[1]),
        ("B", middle[0], robust_max[0], middle[1], robust_max[1]),
        ("C", robust_min[0], middle[0], robust_min[1], middle[1]),
        ("D", middle[0], robust_max[0], robust_min[1], middle[1]),
    )
    regions = []
    for panel_id, x0, x1, y0, y1 in definitions:
        x0, x1 = x0 - expand_x, x1 + expand_x
        y0, y1 = y0 - expand_y, y1 + expand_y
        mask = ((vertices[:, 0] >= x0) & (vertices[:, 0] <= x1) &
                (vertices[:, 1] >= y0) & (vertices[:, 1] <= y1))
        indices = np.flatnonzero(mask)
        if len(indices) == 0:
            continue
        selected = vertices[indices]
        bounds_min, bounds_max = selected.min(0), selected.max(0)
        regions.append({
            "panel_id": panel_id, "vertex_indices": indices,
            "bounds_min": bounds_min, "bounds_max": bounds_max,
            "target": (bounds_min + bounds_max) / 2.0,
        })
    return regions


def render_local_view(
    mesh: TexturedMesh,
    faces: np.ndarray,
    region: dict,
    *,
    size: int = 1024,
    preview_size: int = 320,
    candidate_azimuths: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    elevation_deg: float = 58.0,
    fov_deg: float = 60.0,
    target_fill: float = 0.78,
    preview_callback=None,
) -> LocalView:
    """Select a camera by preview visibility, then render one full-resolution view."""
    target = np.asarray(region["target"], dtype=np.float32)
    bounds_min = np.asarray(region["bounds_min"], dtype=np.float32)
    bounds_max = np.asarray(region["bounds_max"], dtype=np.float32)
    local_indices = np.asarray(region["vertex_indices"], dtype=np.int64)
    scores = []
    best = None
    for azimuth in candidate_azimuths:
        distance = _fit_distance(bounds_min, bounds_max, target, float(azimuth),
                                 elevation_deg, fov_deg, target_fill)
        camera = _camera_position(target, distance, float(azimuth), elevation_deg)
        rgb, index_map, depth, face_map = render_textured_mesh_view(
            mesh, faces, camera, target, width=preview_size,
            height=preview_size, fov_deg=fov_deg)
        hit = index_map >= 0
        local_hit = hit & np.isin(index_map, local_indices)
        local_pixels = int(local_hit.sum())
        outside_pixels = int(hit.sum()) - local_pixels
        visible_vertices = int(np.unique(index_map[local_hit]).size)
        score = local_pixels - 0.20 * outside_pixels + 4.0 * visible_vertices
        record = {
            "azimuth_deg": float(azimuth), "distance": float(distance),
            "local_pixels": local_pixels, "outside_pixels": outside_pixels,
            "visible_local_vertices": visible_vertices, "score": float(score),
        }
        scores.append(record)
        if preview_callback is not None:
            preview_callback(region["panel_id"], record, rgb, index_map, depth, face_map)
        if best is None or score > best[0]:
            best = (score, float(azimuth), camera)
    assert best is not None
    _, azimuth, camera = best
    rgb, index_map, depth, face_map = render_textured_mesh_view(
        mesh, faces, camera, target, width=size, height=size, fov_deg=fov_deg)
    return LocalView(
        panel_id=str(region["panel_id"]), rgb=rgb, index_map=index_map,
        depth=depth, face_map=face_map, camera_position=camera, target=target,
        azimuth_deg=azimuth, bounds_min=bounds_min, bounds_max=bounds_max,
        candidate_scores=tuple(scores),
    )
