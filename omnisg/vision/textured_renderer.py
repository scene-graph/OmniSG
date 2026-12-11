"""Headless UV-textured mesh rendering with pixel-to-point correspondence.

Open3D's CPU ray caster returns the hit triangle and barycentric coordinates
for every camera ray. The same hit record samples the OBJ texture and selects
an original mesh vertex for ``index_map``, keeping RGB and 3D back-projection
pixel-aligned.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TexturedMesh:
    obj_path: Path
    vertices: np.ndarray
    triangles: np.ndarray
    triangle_uvs: np.ndarray
    triangle_texture_ids: np.ndarray
    textures: tuple[np.ndarray, ...]


def find_textured_obj(source_path: str | Path) -> Path | None:
    """Return a sibling textured OBJ when all referenced textures are readable."""
    parent = Path(source_path).resolve().parent
    for obj in sorted(parent.glob("*.obj")):
        try:
            mesh = load_textured_mesh(str(obj))
        except (OSError, ValueError):
            continue
        if mesh.textures:
            return obj
    return None


def _obj_index(raw: str, length: int) -> int:
    value = int(raw)
    return value - 1 if value > 0 else length + value


def _read_material_textures(obj_path: Path, libraries: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for library in libraries:
        mtl_path = obj_path.parent / library
        if not mtl_path.exists():
            continue
        material = None
        for raw in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            fields = raw.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            key = fields[0].lower()
            if key == "newmtl" and len(fields) > 1:
                material = fields[1]
            elif key == "map_kd" and material and len(fields) > 1:
                result[material] = obj_path.parent / fields[-1]
    return result


@lru_cache(maxsize=8)
def load_textured_mesh(obj_path_string: str) -> TexturedMesh:
    """Load OBJ vertices, per-face-corner UVs, materials and textures."""
    from PIL import Image

    obj_path = Path(obj_path_string).resolve()
    vertices: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    pending_faces: list[tuple[list[str], str | None]] = []
    libraries: list[str] = []
    material = None
    for raw in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = raw.strip().split()
        if not fields or fields[0].startswith("#"):
            continue
        key = fields[0].lower()
        if key == "v" and len(fields) >= 4:
            vertices.append((float(fields[1]), float(fields[2]), float(fields[3])))
        elif key == "vt" and len(fields) >= 3:
            uvs.append((float(fields[1]), float(fields[2])))
        elif key == "mtllib" and len(fields) >= 2:
            libraries.extend(fields[1:])
        elif key == "usemtl" and len(fields) >= 2:
            material = fields[1]
        elif key == "f" and len(fields) >= 4:
            pending_faces.append((fields[1:], material))
    if not vertices or not uvs or not pending_faces:
        raise ValueError(f"OBJ has no textured triangle data: {obj_path}")

    material_paths = _read_material_textures(obj_path, libraries)
    if not material_paths:
        fallback = next(iter(sorted(obj_path.parent.glob("*.png"))), None)
        if fallback is None:
            raise ValueError(f"OBJ has no readable diffuse texture: {obj_path}")
        material_paths["__fallback__"] = fallback
    texture_paths = list(dict.fromkeys(material_paths.values()))
    texture_id = {path: i for i, path in enumerate(texture_paths)}
    textures = []
    for path in texture_paths:
        if not path.exists():
            raise ValueError(f"OBJ diffuse texture does not exist: {path}")
        textures.append(np.asarray(Image.open(path).convert("RGB")))

    triangles: list[list[int]] = []
    triangle_uvs: list[list[tuple[float, float]]] = []
    triangle_texture_ids: list[int] = []
    for tokens, face_material in pending_faces:
        corners = []
        for token in tokens:
            parts = token.split("/")
            if len(parts) < 2 or not parts[1]:
                raise ValueError(f"OBJ face is missing UV coordinates: {obj_path}")
            corners.append((_obj_index(parts[0], len(vertices)),
                            _obj_index(parts[1], len(uvs))))
        texture_path = material_paths.get(face_material)
        if texture_path is None and len(texture_paths) == 1:
            texture_path = texture_paths[0]
        if texture_path is None:
            raise ValueError(f"material {face_material!r} has no diffuse texture")
        for j in range(1, len(corners) - 1):
            tri = (corners[0], corners[j], corners[j + 1])
            triangles.append([corner[0] for corner in tri])
            triangle_uvs.append([uvs[corner[1]] for corner in tri])
            triangle_texture_ids.append(texture_id[texture_path])
    return TexturedMesh(
        obj_path=obj_path,
        vertices=np.asarray(vertices, dtype=np.float32),
        triangles=np.asarray(triangles, dtype=np.int64),
        triangle_uvs=np.asarray(triangle_uvs, dtype=np.float32),
        triangle_texture_ids=np.asarray(triangle_texture_ids, dtype=np.int32),
        textures=tuple(textures),
    )


def _align_face_attributes(mesh: TexturedMesh, faces: np.ndarray):
    """Align OBJ UV/material data to a PLY face subset and vertex order."""
    lookup: dict[tuple[int, int, int], int] = {}
    for index, tri in enumerate(mesh.triangles):
        lookup.setdefault(tuple(sorted(map(int, tri))), index)
    uvs = np.empty((len(faces), 3, 2), dtype=np.float32)
    materials = np.empty(len(faces), dtype=np.int32)
    missing = 0
    for out_index, face in enumerate(faces):
        source_index = lookup.get(tuple(sorted(map(int, face))))
        if source_index is None:
            missing += 1
            continue
        source_face = mesh.triangles[source_index]
        by_vertex = {int(vertex): mesh.triangle_uvs[source_index, corner]
                     for corner, vertex in enumerate(source_face)}
        uvs[out_index] = [by_vertex[int(vertex)] for vertex in face]
        materials[out_index] = mesh.triangle_texture_ids[source_index]
    if missing:
        raise ValueError(
            f"{missing}/{len(faces)} PLY faces could not be matched to textured OBJ faces")
    return uvs, materials


def _bilinear(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinearly sample an RGB texture at OBJ UV coordinates."""
    height, width = texture.shape[:2]
    u = np.clip(uv[:, 0], 0.0, 1.0)
    v = np.clip(uv[:, 1], 0.0, 1.0)
    x = u * (width - 1)
    y = (1.0 - v) * (height - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]
    top = texture[y0, x0].astype(np.float32) * (1.0 - wx) + texture[y0, x1] * wx
    bottom = texture[y1, x0].astype(np.float32) * (1.0 - wx) + texture[y1, x1] * wx
    return (top * (1.0 - wy) + bottom * wy).clip(0, 255).astype(np.uint8)


@dataclass(frozen=True)
class PreparedTexturedScene:
    """Per-scene render data that does not depend on the camera (reusable, thread-safe)."""
    faces: np.ndarray
    face_uvs: np.ndarray
    face_materials: np.ndarray
    scene: object


def prepare_textured_scene(mesh: TexturedMesh, faces: np.ndarray) -> PreparedTexturedScene:
    """Align UVs/materials and build the raycasting scene once, for many views."""
    import open3d as o3d

    faces = np.asarray(faces, dtype=np.int64)
    face_uvs, face_materials = _align_face_attributes(mesh, faces)
    tensor_mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(mesh.vertices, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(faces, dtype=o3d.core.Dtype.UInt32),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor_mesh)
    # Build the acceleration structure now, so later concurrent queries only read it.
    scene.cast_rays(o3d.core.Tensor(np.zeros((1, 6), np.float32)))
    return PreparedTexturedScene(faces, face_uvs, face_materials, scene)


def render_textured_mesh_view(
        mesh: TexturedMesh, faces: np.ndarray,
        cam_pos: np.ndarray, target: np.ndarray,
        width: int = 768, height: int = 768, fov_deg: float = 60.0,
        prepared: PreparedTexturedScene | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render RGB, point-index, depth and local-face maps without a display.

    Pass `prepared` (from prepare_textured_scene for the same mesh and faces) to skip
    the per-call UV alignment and scene build when rendering many views.
    """
    import open3d as o3d

    if prepared is None:
        prepared = prepare_textured_scene(mesh, faces)
    faces, face_uvs, face_materials, scene = (
        prepared.faces, prepared.face_uvs, prepared.face_materials, prepared.scene)

    forward = np.asarray(target, dtype=np.float32) - np.asarray(cam_pos, dtype=np.float32)
    forward /= np.linalg.norm(forward) + 1e-9
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(forward @ world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right) + 1e-9
    camera_up = np.cross(right, forward)

    rays = scene.create_rays_pinhole(
        fov_deg=float(fov_deg), center=np.asarray(target, dtype=np.float32),
        # Open3D's pinhole helper derives its horizontal axis with the opposite
        # cross-product convention to the legacy renderer. Negating camera_up
        # keeps named ring views in the same image orientation as before.
        eye=np.asarray(cam_pos, dtype=np.float32), up=-camera_up,
        width_px=int(width), height_px=int(height))
    hits = scene.cast_rays(rays)
    primitive = hits["primitive_ids"].numpy().astype(np.int64)
    bary12 = hits["primitive_uvs"].numpy().astype(np.float32)
    depth = hits["t_hit"].numpy().astype(np.float32)
    valid = primitive != int(o3d.t.geometry.RaycastingScene.INVALID_ID)

    rgb = np.full((height, width, 3), 245, dtype=np.uint8)
    index_map = np.full((height, width), -1, dtype=np.int32)
    face_map = np.full((height, width), -1, dtype=np.int32)
    depth_map = np.full((height, width), np.nan, dtype=np.float32)
    if not valid.any():
        return rgb, index_map, depth_map, face_map

    face_ids = primitive[valid]
    uv12 = bary12[valid]
    weights = np.column_stack((1.0 - uv12[:, 0] - uv12[:, 1],
                               uv12[:, 0], uv12[:, 1]))
    hit_uvs = (face_uvs[face_ids] * weights[:, :, None]).sum(axis=1)
    hit_materials = face_materials[face_ids]
    pixels = np.empty((len(face_ids), 3), dtype=np.uint8)
    for material_id in np.unique(hit_materials):
        select = hit_materials == material_id
        pixels[select] = _bilinear(mesh.textures[int(material_id)], hit_uvs[select])
    rgb[valid] = pixels

    nearest_corner = weights.argmax(axis=1)
    hit_faces = faces[face_ids]
    index_map[valid] = hit_faces[np.arange(len(hit_faces)), nearest_corner].astype(np.int32)
    face_map[valid] = face_ids.astype(np.int32)
    depth_map[valid] = depth[valid]
    return rgb, index_map, depth_map, face_map
