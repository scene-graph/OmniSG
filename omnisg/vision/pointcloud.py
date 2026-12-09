"""Point cloud foundation library (M5 route A, OmniSG-Design.md §4.4).

Three capability blocks, all numpy/scipy, zero CUDA dependencies:
  1. Loading: .ply (plyfile, ascii/binary; recognizes the 3RScan annotation field
     objectId as a fast path to GT instances) and ascii .pcd; deterministic
     downsampling for very large point clouds.
  2. Multi-view rendering: pure-numpy point splat rendering (painter's algorithm,
     far→near overwrite) that also produces a **pixel→point index map** — this is
     what back-projects 2D segmentation masks onto 3D point sets, with no real
     depth map required. Indoor scans usually lack a ceiling, so cameras use a
     high-elevation ring plus top-down views.
  3. Geometry: context-free utilities (upright (yaw-only) OBB, point clustering,
     footprint overlap, etc.) for instance-segmentation fallback and geometric
     predicate computation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

def _quiet_matmul():
    """macOS Accelerate emits spurious divide/overflow RuntimeWarnings for matmul
    (inputs and outputs are all finite); silence them locally around the specific
    matrix ops. A fresh errstate instance per call (reusing one instance
    concurrently is not thread-safe)."""
    return np.errstate(divide="ignore", over="ignore", invalid="ignore")

# ------------------------------------------------------------------- loading


def load_pointcloud(path: str, max_points: int = 400_000,
                    densify_to: int = 0, seed: int = 0) -> dict:
    """Load a point cloud → {points float32 (N,3), colors uint8 (N,3)|None,
    gt_instance int32 (N,)|None, gt_labels {id: label}|None,
    faces uint32 (F,3)|None, true_colors bool}.

    - When the PLY carries triangle faces (3RScan annotated point clouds are
      really meshes), keep faces for solid rendering; if a textured obj sits in
      the same directory, sample **true appearance colors** from the texture to
      replace the fake instance colors;
    - When densify_to > vertex count, densify by sampling surface points on the
      faces (appended after the original vertices, so face indices are
      unaffected) — virtual-view renders look more solid and SAM3/VLM inputs are clearer;
    - Downsample only above max_points (faces become invalid and are dropped).
      Fixed seed for reproducibility.
    """
    p = Path(path)
    if p.suffix.lower() == ".ply":
        data = _load_ply(p)
    elif p.suffix.lower() == ".pcd":
        data = _load_pcd_ascii(p)
        data.setdefault("faces", None)
    elif p.suffix.lower() in {".npy", ".npz"}:
        array = np.load(p, allow_pickle=False)
        if p.suffix.lower()==".npz":
            with array:
                points=np.asarray(array['points']).copy()
                colors=np.asarray(array['colors']).copy() if 'colors' in array else None
                gt=np.asarray(array['gt_instance']).copy() if 'gt_instance' in array else None
        else:
            if array.ndim!=2 or array.shape[1] not in (3,6):raise ValueError('NPY point cloud must be N x 3 or N x 6 xyz/RGB')
            points,colors,gt=array[:,:3],array[:,3:] if array.shape[1]==6 else None,None
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():raise ValueError('point cloud coordinates must be finite N x 3')
        if colors is not None:
            if colors.shape!=points.shape or not np.isfinite(colors).all():raise ValueError('point cloud colors must be finite N x 3')
            if np.issubdtype(colors.dtype,np.floating) and colors.max()<=1:colors=colors*255
            if colors.min()<0 or colors.max()>255:raise ValueError('point cloud colors must be 0..255 or normalized 0..1')
            colors=colors.astype(np.uint8)
        if gt is not None and (gt.shape!=(len(points),) or not np.issubdtype(gt.dtype,np.integer)):raise ValueError('gt_instance must contain one integer per point')
        data={'points':points.astype(np.float32),'colors':colors,'gt_instance':gt,'gt_labels':None,'faces':None}
    else:
        raise ValueError(f"unsupported point-cloud format {p.suffix} (supported: .ply / .pcd / .npy / .npz)")

    data["true_colors"] = False
    if p.suffix.lower() == ".ply":
        true = _true_colors_from_mesh(p, data["points"])
        if true is not None:
            data["colors"] = true
            data["true_colors"] = True

    n = len(data["points"])
    data["n_base"] = n
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
        for key in ("points", "colors", "gt_instance"):
            if data.get(key) is not None:
                data[key] = data[key][idx]
        data["faces"] = None  # vertices were thinned; face indices are invalid
        data["n_base"] = max_points
    elif data.get("faces") is not None and densify_to > n:
        extra = min(densify_to, max_points) - n
        pts, cols, gt = densify_mesh(data["points"], data["colors"], data["faces"],
                                     extra, data.get("gt_instance"), seed=seed)
        if len(pts):
            data["points"] = np.concatenate([data["points"], pts])
            if data["colors"] is not None and cols is not None:
                data["colors"] = np.concatenate([data["colors"], cols])
            if data.get("gt_instance") is not None and gt is not None:
                data["gt_instance"] = np.concatenate([data["gt_instance"], gt])
    return data


def _load_ply(p: Path) -> dict:
    from plyfile import PlyData

    ply = PlyData.read(str(p))
    v = ply["vertex"].data
    names = v.dtype.names
    points = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    colors = None
    if {"red", "green", "blue"} <= set(names):
        colors = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)
    gt_instance = None
    if "objectId" in names:  # 3RScan annotated point cloud: per-vertex GT instance id
        gt_instance = np.asarray(v["objectId"], dtype=np.int32)
    faces = None
    if "face" in [el.name for el in ply.elements]:
        fd = ply["face"].data
        fname = fd.dtype.names[0]  # vertex_indices / vertex_index
        tri = [list(t) for t in fd[fname] if len(t) == 3]
        if tri:
            faces = np.asarray(tri, dtype=np.uint32)
    gt_labels = _load_sibling_labels(p)
    return {"points": points, "colors": colors, "faces": faces,
            "gt_instance": gt_instance, "gt_labels": gt_labels}


def _true_colors_from_mesh(ply_path: Path, points: np.ndarray) -> Optional[np.ndarray]:
    """3RScan: the annotated PLY's RGB is fake instance coloring; sample each
    vertex's true appearance color from the textured mesh.refined.v2.obj in the
    same directory (enabled only when vertex order matches)."""
    obj_path = next(iter(sorted(ply_path.parent.glob("*.obj"))), None)
    if obj_path is None:
        return None
    try:
        from PIL import Image

        verts, uvs, vert_uv = [], [], {}
        tex_name = None
        for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                verts.append((float(t[1]), float(t[2]), float(t[3])))
            elif t[0] == "vt":
                uvs.append((float(t[1]), float(t[2])))
            elif t[0] == "f":
                for token in t[1:]:
                    parts = token.split("/")
                    if len(parts) >= 2 and parts[1]:
                        vi = int(parts[0]) - 1
                        if vi not in vert_uv:
                            vert_uv[vi] = int(parts[1]) - 1
        if len(verts) != len(points) or not uvs or not vert_uv:
            return None
        verts_arr = np.asarray(verts, dtype=np.float32)
        if float(np.abs(verts_arr[:1000] - points[:1000]).max()) > 1e-2:
            return None  # vertex order mismatch; give up (avoid mis-coloring)
        # Texture: the mtl's map_Kd; if missing, look for a png in the same directory
        mtl = next(iter(sorted(ply_path.parent.glob("*.mtl"))), None)
        if mtl is not None:
            for line in mtl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().lower().startswith("map_kd"):
                    tex_name = line.split()[-1]
                    break
        tex_path = (ply_path.parent / tex_name if tex_name else None)
        if tex_path is None or not tex_path.exists():
            tex_path = next(iter(sorted(ply_path.parent.glob("*.png"))), None)
        if tex_path is None:
            return None
        tex = np.asarray(Image.open(tex_path).convert("RGB"))
        h, w = tex.shape[:2]
        uv_arr = np.asarray(uvs, dtype=np.float64)
        colors = np.full((len(points), 3), 150, dtype=np.uint8)
        vi = np.fromiter(vert_uv.keys(), dtype=np.int64)
        ti = np.fromiter(vert_uv.values(), dtype=np.int64)
        px = np.clip((uv_arr[ti, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
        py = np.clip((1.0 - uv_arr[ti, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
        colors[vi] = tex[py, px]
        return colors
    except Exception:
        return None


def densify_mesh(points: np.ndarray, colors: Optional[np.ndarray],
                 faces: np.ndarray, extra: int,
                 gt_instance: Optional[np.ndarray] = None,
                 seed: int = 0) -> tuple:
    """Sample extra surface points on triangle faces, area-weighted (barycentric-interpolated colors; instance id from the nearest corner).

    Returns (new_points, new_colors, new_gt) — new points only, for the caller to append."""
    rng = np.random.default_rng(seed)
    a = points[faces[:, 0]].astype(np.float64)
    b = points[faces[:, 1]].astype(np.float64)
    c = points[faces[:, 2]].astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = areas.sum()
    if total <= 0 or extra <= 0:
        empty = np.empty((0, 3))
        return empty.astype(np.float32), None, None
    pick = rng.choice(len(faces), size=extra, p=areas / total)
    r1 = np.sqrt(rng.random(extra))
    r2 = rng.random(extra)
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2  # uniform barycentric coordinates
    pts = (a[pick] * w0[:, None] + b[pick] * w1[:, None] + c[pick] * w2[:, None])
    cols = None
    if colors is not None:
        cf = colors.astype(np.float64)
        cols = (cf[faces[pick, 0]] * w0[:, None] + cf[faces[pick, 1]] * w1[:, None]
                + cf[faces[pick, 2]] * w2[:, None]).clip(0, 255).astype(np.uint8)
    gt = None
    if gt_instance is not None:
        corner = np.argmax(np.stack([w0, w1, w2], axis=1), axis=1)
        gt = gt_instance[faces[pick, corner]]  # per row, take the instance of the highest-weight corner
    return pts.astype(np.float32), cols, gt


def _load_sibling_labels(p: Path) -> Optional[dict]:
    """semseg.v2.json in the 3RScan scene directory → {objectId: label}."""
    import json

    for cand in ("semseg.v2.json", "semseg.json"):
        f = p.parent / cand
        if f.exists():
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                return {int(g["id"]): str(g.get("label") or "object")
                        for g in data.get("segGroups", [])}
            except Exception:
                return None
    return None


def _load_pcd_ascii(p: Path) -> dict:
    """Minimal ascii .pcd parser (x y z [rgb]); binary pcd not supported yet."""
    fields, count, data_start, binary = [], 0, 0, False
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, line in enumerate(lines):
        t = line.split()
        if not t:
            continue
        if t[0] == "FIELDS":
            fields = t[1:]
        elif t[0] == "POINTS":
            count = int(t[1])
        elif t[0] == "DATA":
            binary = t[1] != "ascii"
            data_start = i + 1
            break
    if binary:
        raise ValueError("binary .pcd not supported yet; convert to ascii or .ply")
    rows = np.loadtxt(lines[data_start:data_start + count], dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None]
    ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
    points = rows[:, [ix, iy, iz]].astype(np.float32)
    colors = None
    if "rgb" in fields:  # PCL packed float rgb
        packed = rows[:, fields.index("rgb")].astype(np.float32).view(np.uint32)
        colors = np.stack([(packed >> 16) & 255, (packed >> 8) & 255,
                           packed & 255], axis=1).astype(np.uint8)
    return {"points": points, "colors": colors,
            "gt_instance": None, "gt_labels": None}


# ----------------------------------------------------------------- rendering


def make_views(points: np.ndarray, n_ring: int = 8, n_top: int = 1,
               elevation_deg: float = 50.0, *, camera_mode: str = "orbit",
               eye_height: float = 3.0, pitch_deg: float = -45.0) -> list[dict]:
    """Ring + top-down camera poses. Indoor scans have no ceiling, so looking in from above avoids wall occlusion."""
    # Keep the robust boundary midpoint as the target, with the original
    # full-scene diagonal controlling the orbit distance.
    lower, upper = np.quantile(points, [0.01, 0.99], axis=0)
    center = (lower + upper) / 2.0
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    radius = max(extent * 0.3, 1.0)
    if camera_mode not in {"orbit", "center"}:
        raise ValueError("camera_mode must be orbit or center")
    if eye_height <= 0 or not np.isfinite(eye_height):
        raise ValueError("eye_height must be positive and finite")
    if not np.isfinite(pitch_deg) or abs(pitch_deg) >= 89:
        raise ValueError("pitch_deg must be finite and between -89 and 89")
    eye = np.array([center[0], center[1], lower[2] + eye_height])
    views = []
    el = np.deg2rad(elevation_deg)
    for i in range(n_ring):
        az = 2 * np.pi * i / n_ring
        pos = center + radius * np.array([np.cos(az) * np.cos(el),
                                          np.sin(az) * np.cos(el), np.sin(el)])
        target = center
        if camera_mode == "center":
            pos = eye.copy()
            pitch = np.deg2rad(pitch_deg)
            target = pos + np.array([np.cos(az) * np.cos(pitch),
                                     np.sin(az) * np.cos(pitch), np.sin(pitch)])
        views.append({"name": f"ring_{i}", "pos": pos, "target": target})
    for j in range(n_top):
        # offset the top-down view slightly; straight overhead lacks reference cues
        off = np.array([0.15 * radius * (j - (n_top - 1) / 2), 0.05 * radius, 0])
        views.append({"name": f"top_{j}",
                      "pos": center + off + np.array([0, 0, radius]),
                      "target": center})
    return views


def render_view(points: np.ndarray, colors: Optional[np.ndarray],
                cam_pos: np.ndarray, target: np.ndarray,
                width: int = 768, height: int = 768, fov_deg: float = 60.0,
                splat: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """numpy point splat rendering. Returns (rgb uint8 (H,W,3), index_map int32 (H,W)).

    index_map[y, x] = index of the nearest point at that pixel (-1 = empty) — the
    bridge for back-projecting 2D masks.
    Painter's algorithm: sort by depth far→near, then scatter-assign so near
    points naturally overwrite far ones.
    """
    fwd = target - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, fwd)

    rel = points - cam_pos
    with _quiet_matmul():
        z = rel @ fwd
        x = rel @ right
        y = rel @ up
    valid = z > 1e-3
    f = (width / 2) / np.tan(np.deg2rad(fov_deg) / 2)
    px = (width / 2 + f * x / np.maximum(z, 1e-6)).astype(np.int32)
    py = (height / 2 - f * y / np.maximum(z, 1e-6)).astype(np.int32)
    valid &= (px >= 0) & (px < width) & (py >= 0) & (py < height)

    idx = np.nonzero(valid)[0]
    order = idx[np.argsort(-z[idx])]  # far → near
    rgb = np.full((height, width, 3), 245, dtype=np.uint8)
    index_map = np.full((height, width), -1, dtype=np.int32)
    cols = (colors if colors is not None
            else np.full((len(points), 3), 128, dtype=np.uint8))
    pxo, pyo = px[order], py[order]
    co = cols[order]
    for dy in range(-splat, splat + 1):
        for dx in range(-splat, splat + 1):
            yy = np.clip(pyo + dy, 0, height - 1)
            xx = np.clip(pxo + dx, 0, width - 1)
            rgb[yy, xx] = co
            index_map[yy, xx] = order
    return rgb, index_map


def _camera_axes(cam_pos: np.ndarray, target: np.ndarray):
    fwd = target - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, fwd)
    return fwd, right, up


def render_mesh_view(points: np.ndarray, colors: Optional[np.ndarray],
                     faces: np.ndarray, cam_pos: np.ndarray, target: np.ndarray,
                     width: int = 768, height: int = 768,
                     fov_deg: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Solid triangle-mesh rendering (painter's algorithm + flat shading + mild Lambert lighting).

    Point-splat "dot matrix" images are too far from the photo distribution, so
    SAM3/VLM recognition suffers; when triangle faces exist, solid rendering looks
    close to mesh screenshots in papers. Returns (rgb, index_map), where
    index_map[y,x] = first-vertex index of the triangle at that pixel (-1 = empty)
    — back-projection semantics identical to render_view. Per-face polygon fill in
    PIL's C layer; both images (color + face id) are drawn in the same order so
    occlusion stays consistent.
    """
    from PIL import Image, ImageDraw

    fwd, right, up = _camera_axes(cam_pos, target)
    rel = points - cam_pos
    with _quiet_matmul():
        z = rel @ fwd
        x = rel @ right
        y = rel @ up
    f = (width / 2) / np.tan(np.deg2rad(fov_deg) / 2)
    zc = np.maximum(z, 1e-6)
    px = width / 2 + f * x / zc
    py = height / 2 - f * y / zc
    v_ok = z > 1e-3

    fa, fb, fc = faces[:, 0], faces[:, 1], faces[:, 2]
    ok = v_ok[fa] & v_ok[fb] & v_ok[fc]
    # cull faces entirely off-screen (partially off-screen ones are clipped by PIL)
    fx = np.stack([px[fa], px[fb], px[fc]], axis=1)
    fy = np.stack([py[fa], py[fb], py[fc]], axis=1)
    ok &= (fx.max(axis=1) >= 0) & (fx.min(axis=1) < width)
    ok &= (fy.max(axis=1) >= 0) & (fy.min(axis=1) < height)
    idx = np.nonzero(ok)[0]
    depth = (z[fa[idx]] + z[fb[idx]] + z[fc[idx]]) / 3
    order = idx[np.argsort(-depth)]  # far → near

    cols = (colors if colors is not None
            else np.full((len(points), 3), 150, dtype=np.uint8)).astype(np.float64)
    face_col = (cols[fa[order]] + cols[fb[order]] + cols[fc[order]]) / 3
    # Mild lighting: modulate brightness (0.72–1.0) by the angle between face normal and a fixed light direction, giving shapes depth
    light = np.array([0.35, 0.25, 0.9])
    light = light / np.linalg.norm(light)
    with _quiet_matmul():
        n_vec = np.cross(points[fb[order]] - points[fa[order]],
                         points[fc[order]] - points[fa[order]])
        n_norm = np.linalg.norm(n_vec, axis=1) + 1e-9
        shade = 0.72 + 0.28 * np.abs(n_vec @ light) / n_norm
    face_col = (face_col * shade[:, None]).clip(0, 255).astype(np.uint8)

    img = Image.new("RGB", (width, height), (245, 245, 245))
    idm = Image.new("I", (width, height), -1)
    draw = ImageDraw.Draw(img)
    draw_id = ImageDraw.Draw(idm)
    oxa, oya = fx[order], fy[order]
    first_vert = fa[order]
    for i in range(len(order)):
        poly = [(oxa[i, 0], oya[i, 0]), (oxa[i, 1], oya[i, 1]),
                (oxa[i, 2], oya[i, 2])]
        draw.polygon(poly, fill=tuple(face_col[i]))
        draw_id.polygon(poly, fill=int(first_vert[i]))
    return np.asarray(img), np.asarray(idm, dtype=np.int32)


def strip_ceiling_faces(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Strip ceiling-like faces (near-vertical normal + located in the upper part of the room height).

    Solid rendering from outside is blocked by a roofed room; after removing the
    ceiling while keeping walls, high-elevation ring / top-down views can see into
    the room (wall normals are horizontal, so walls are unaffected).
    """
    z = points[:, 2]
    z_floor = float(np.percentile(z, 1))
    z_top = float(np.percentile(z, 98))
    height = max(z_top - z_floor, 0.5)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    with _quiet_matmul():
        n_vec = np.cross(b - a, c - a)
        n_norm = np.linalg.norm(n_vec, axis=1) + 1e-9
    horiz = np.abs(n_vec[:, 2]) / n_norm > 0.7
    high = (a[:, 2] + b[:, 2] + c[:, 2]) / 3 > z_floor + 0.6 * height
    return faces[~(horiz & high)]


def backproject_mask(mask: np.ndarray, index_map: np.ndarray) -> np.ndarray:
    """2D bool mask → array of 3D point indices (sorted ascending, deduplicated)."""
    ids = index_map[mask]
    ids = ids[ids >= 0]
    return np.unique(ids)


# ------------------------------------------------------------------ geometry


def upright_obb(points: np.ndarray) -> dict:
    """Upright (yaw-only) OBB: PCA in the xy plane sets the orientation, the z axis stays vertical.

    Returns {center [3], size [3], yaw float}; schema Box3D.rotation stores [yaw].
    """
    xy = points[:, :2].astype(np.float64)  # Accelerate's mixed-precision matmul emits spurious warnings
    mean = xy.mean(axis=0)
    cov = np.cov((xy - mean).T) if len(xy) > 1 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, np.argmax(evals)]
    yaw = float(np.arctan2(major[1], major[0]))
    c, s = np.cos(-yaw), np.sin(-yaw)
    with _quiet_matmul():
        rot = (xy - mean) @ np.array([[c, -s], [s, c]]).T
        min2, max2 = rot.min(axis=0), rot.max(axis=0)
        center2 = mean + ((min2 + max2) / 2) @ np.array([[c, s], [-s, c]])
    zmin, zmax = float(points[:, 2].min()), float(points[:, 2].max())
    return {
        "center": [float(center2[0]), float(center2[1]), (zmin + zmax) / 2],
        "size": [float(max2[0] - min2[0]), float(max2[1] - min2[1]), zmax - zmin],
        "yaw": yaw,
    }


def cluster_dbscan(points: np.ndarray, eps: float, min_points: int) -> np.ndarray:
    """Simple DBSCAN over a cKDTree (returns (N,) labels, -1 = noise)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    n = len(points)
    labels = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    cluster = 0
    neighbors_of = tree.query_ball_point  # lazy queries; avoids a one-shot N×N
    for i in range(n):
        if visited[i]:
            continue
        seeds = neighbors_of(points[i], eps)
        if len(seeds) < min_points:
            visited[i] = True
            continue
        # BFS expansion
        labels[i] = cluster
        visited[i] = True
        queue = [j for j in seeds if not visited[j]]
        while queue:
            j = queue.pop()
            if visited[j]:
                continue
            visited[j] = True
            labels[j] = cluster
            nb = neighbors_of(points[j], eps)
            if len(nb) >= min_points:
                queue.extend(k for k in nb if not visited[k])
        cluster += 1
    return labels


def footprint_overlap(points_a: np.ndarray, points_b: np.ndarray,
                      grid: float = 0.05) -> float:
    """Fraction of A's xy-projected footprint covered by B (rasterized approximation)."""
    def cells(pts):
        return set(map(tuple, np.floor(pts[:, :2] / grid).astype(np.int64)))

    ca, cb = cells(points_a), cells(points_b)
    if not ca:
        return 0.0
    return len(ca & cb) / len(ca)


def aabb_distance(min_a, max_a, min_b, max_b) -> float:
    """Minimum gap between two AABBs (0 if intersecting)."""
    gap = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(gap))
