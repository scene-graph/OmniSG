"""Calibrated, aligned RGB-D frames -> a metric point cloud (world Z up).

Two consumers share the manifest reader below:
- ``load_rgbd``: back-projects a few frames and concatenates the points (original
  RGB-D route, no fusion);
- ``vision.rgbd_tsdf.reconstruct_mesh``: TSDF-fuses the frames into a triangle mesh
  for the node-first 3D pipeline.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image

def _local(root, value):
    p = (root / str(value)).resolve()
    p.relative_to(root.resolve())
    if not p.is_file():
        raise FileNotFoundError(p)
    return p

def read_manifest(source):
    """Parse camera.json -> {root, K (3x3), depth_scale, frames, meta}. ``frames`` is the raw
    frame list (each with relative ``color``/``depth`` and optional ``camera_to_world``)."""
    root = Path(source)
    manifest = root / 'camera.json' if root.is_dir() else root
    if not manifest.is_file():
        raise ValueError('RGB-D requires camera.json with intrinsics, depth_scale and camera_to_world')
    root = manifest.parent
    meta = json.loads(manifest.read_text())
    intr = meta.get('intrinsics')
    if isinstance(intr, dict):
        if not {'fx', 'fy', 'cx', 'cy'} <= intr.keys():
            raise ValueError('intrinsics requires fx, fy, cx and cy')
        K = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]], dtype=float)
    else:
        K = np.asarray(intr, dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or (K[1, 1] <= 0) or (not np.allclose(K[2], [0, 0, 1])):
        raise ValueError('invalid RGB-D camera intrinsics')
    scale = float(meta.get('depth_scale', 0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('depth_scale must be positive raw units per metre')
    frames = meta.get('frames')
    if frames is None:
        (color_dir, depth_dir) = (root / 'color', root / 'depth')
        colors = {p.stem: p for p in color_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}}
        depths = {p.stem: p for p in depth_dir.iterdir() if p.suffix.lower() in {'.png', '.tif', '.tiff', '.npy'}}
        frames = [{'color': str(colors[k].relative_to(root)), 'depth': str(depths[k].relative_to(root))} for k in sorted(colors.keys() & depths.keys())]
    if not isinstance(frames, list) or not frames:
        raise ValueError('RGB-D has no matched color/depth frames')
    return {'root': root, 'K': K, 'depth_scale': scale, 'frames': frames, 'meta': meta}

def read_frame(manifest, frame):
    """Load one frame -> (color path, depth path, rgb uint8 HxWx3, raw depth HxW, camera_to_world 4x4)."""
    root, meta = manifest['root'], manifest['meta']
    color_path = _local(root, frame['color'])
    depth_path = _local(root, frame['depth'])
    with Image.open(color_path) as im:
        rgb = np.asarray(im.convert('RGB'))
    if depth_path.suffix.lower() == '.npy':
        depth = np.load(depth_path, allow_pickle=False)
    else:
        with Image.open(depth_path) as im:
            depth = np.asarray(im)
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError('RGB-D color and depth must be aligned at identical resolution')
    T = np.asarray(frame.get('camera_to_world', meta.get('camera_to_world')), dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or (not np.allclose(T[3], [0, 0, 0, 1])):
        raise ValueError('camera_to_world 4x4 pose required for each frame; world must use metres and Z up')
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=0.001) or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=0.001):
        raise ValueError('camera_to_world rotation is not rigid')
    return color_path, depth_path, rgb, depth, T

def load_rgbd(source, cfg=None):
    cfg = cfg or {}
    manifest = read_manifest(source)
    K, scale, frames = manifest['K'], manifest['depth_scale'], manifest['frames']
    inverse = np.linalg.inv(K)
    maximum = int(cfg.get('max_frames', 8))
    stride = int(cfg.get('pixel_stride', 2))
    limit = int(cfg.get('max_points', 80000))
    if min(maximum, stride, limit) < 1:
        raise ValueError('RGB-D sampling limits must be positive')
    chosen = np.unique(np.linspace(0, len(frames) - 1, min(maximum, len(frames)), dtype=int))
    points = []
    colors = []
    pixels = []
    records = []
    for fi in chosen:
        color_path, depth_path, rgb, depth, T = read_frame(manifest, frames[int(fi)])
        (yy, xx) = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        z = depth[yy, xx].astype(float) / scale
        valid = np.isfinite(z) & (z >= float(cfg.get('min_depth', 0.1))) & (z <= float(cfg.get('max_depth', 8)))
        (y, x, z) = (yy[valid], xx[valid], z[valid])
        rays = np.stack([x, y, np.ones_like(x)], axis=1) @ inverse.T
        camera = rays * z[:, None]
        world = camera @ T[:3, :3].T + T[:3, 3]
        points.append(world)
        colors.append(rgb[y, x])
        pixels.append(np.stack([np.full(len(x), int(fi)), y, x], axis=1))
        records.append({'frame_index': int(fi), 'color': str(color_path), 'depth': str(depth_path), 'points': len(x), 'camera_to_world': T.tolist()})
    xyz = np.concatenate(points)
    rgb = np.concatenate(colors)
    pixel = np.concatenate(pixels)
    if not len(xyz):
        raise ValueError('RGB-D contains no valid depth samples')
    if len(xyz) > limit:
        idx = np.sort(np.random.default_rng(0).choice(len(xyz), limit, replace=False))
        (xyz, rgb, pixel) = (xyz[idx], rgb[idx], pixel[idx])
    return {'points': xyz.astype(np.float32), 'colors': rgb.astype(np.uint8), 'gt_instance': None, 'gt_labels': None, 'faces': None, 'true_colors': True, 'n_base': len(xyz), 'rgbd_pixels': pixel.astype(np.int32), 'rgbd_frames': records, 'intrinsics': K.tolist(), 'depth_scale': scale}

def unpack_rgbd_archive(source, destination):
    import zipfile, stat, shutil
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum((e.file_size for e in entries)) > 512 * 1024 ** 2:
            raise ValueError('RGB-D archive exceeds file count or 512 MB limit')
        for entry in entries:
            relative = Path(entry.filename)
            if relative.is_absolute() or '..' in relative.parts or '\\' in entry.filename or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError('invalid archive member path')
            out = target / relative
            out.resolve().relative_to(target.resolve())
            if entry.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, out.open('wb') as dest:
                shutil.copyfileobj(src, dest)
    manifests = list(target.rglob('camera.json'))
    if len(manifests) != 1:
        raise ValueError('RGB-D archive must contain exactly one camera.json')
    return manifests[0].parent
