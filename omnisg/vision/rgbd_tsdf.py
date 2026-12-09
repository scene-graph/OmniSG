"""TSDF fusion of a posed RGB-D sequence into a vertex-coloured triangle mesh.

Static-scene assumption: every frame observes the same rigid scene, and
``camera_to_world`` poses (metres, world Z up) are given in camera.json. The mesh
is what the node-first 3D pipeline expects as input (geometry-based view
selection, solid rendering and relationship views all need triangle faces).
"""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = {
    'voxel_size': 0.02,          # metres
    'sdf_trunc': None,           # metres; None -> 4 x voxel_size
    'depth_trunc': 5.0,          # metres; farther depth samples are ignored
    'min_depth': 0.1,            # metres; nearer depth samples are ignored
    'frame_stride': 1,           # integrate every N-th frame (1 = all frames)
    'max_frames': None,          # optional cap, frames spread evenly after the stride
    'min_component_triangles': 1000,  # drop connected mesh fragments smaller than this (stray TSDF surfaces)
}


def tsdf_settings(cfg: dict | None) -> dict:
    s = {**DEFAULTS, **(cfg or {})}
    s['voxel_size'] = float(s['voxel_size'])
    s['sdf_trunc'] = float(s['sdf_trunc']) if s['sdf_trunc'] is not None else 4 * s['voxel_size']
    s['depth_trunc'] = float(s['depth_trunc'])
    s['min_depth'] = float(s['min_depth'])
    s['frame_stride'] = int(s['frame_stride'])
    s['min_component_triangles'] = int(s['min_component_triangles'])
    if s['max_frames'] is not None:
        s['max_frames'] = int(s['max_frames'])
    values = [s['voxel_size'], s['sdf_trunc'], s['depth_trunc']]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('rgbd.tsdf voxel_size, sdf_trunc and depth_trunc must be positive')
    if s['sdf_trunc'] < s['voxel_size']:
        raise ValueError('rgbd.tsdf sdf_trunc must be at least voxel_size')
    if not 0 <= s['min_depth'] < s['depth_trunc']:
        raise ValueError('rgbd.tsdf requires 0 <= min_depth < depth_trunc')
    if s['frame_stride'] < 1 or (s['max_frames'] is not None and s['max_frames'] < 1):
        raise ValueError('rgbd.tsdf frame_stride / max_frames must be positive')
    if s['min_component_triangles'] < 0:
        raise ValueError('rgbd.tsdf min_component_triangles must be >= 0')
    return s


def select_frames(count: int, stride: int, max_frames: int | None) -> list[int]:
    indices = list(range(0, count, stride))
    if max_frames is not None and len(indices) > max_frames:
        picks = np.unique(np.linspace(0, len(indices) - 1, max_frames).round().astype(int))
        indices = [indices[i] for i in picks]
    return indices


def reconstruct_mesh(source, cfg: dict | None = None):
    """Fuse the frames of ``source`` (camera.json or its directory).

    Returns (open3d TriangleMesh with vertex colours, report dict).
    """
    import open3d as o3d

    from .rgbd import read_frame, read_manifest

    s = tsdf_settings(cfg)
    manifest = read_manifest(source)
    K, scale, frames = manifest['K'], manifest['depth_scale'], manifest['frames']
    chosen = select_frames(len(frames), s['frame_stride'], s['max_frames'])
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=s['voxel_size'], sdf_trunc=s['sdf_trunc'],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    records, size = [], None
    for index in chosen:
        _, _, rgb, depth, T = read_frame(manifest, frames[index])
        h, w = depth.shape
        if size is None:
            size = (w, h)
        elif size != (w, h):
            raise ValueError('all RGB-D frames must share one resolution (one intrinsics matrix)')
        metres = depth.astype(np.float32) / scale
        invalid = ~np.isfinite(metres) | (metres < s['min_depth']) | (metres > s['depth_trunc'])
        metres[invalid] = 0.0          # 0 = no measurement for Open3D
        valid = int((~invalid).sum())
        records.append({'frame_index': int(index), 'valid_depth_pixels': valid})
        if not valid:
            continue
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(np.ascontiguousarray(metres)),
            depth_scale=1.0, depth_trunc=s['depth_trunc'], convert_rgb_to_intensity=False)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        volume.integrate(image, intrinsic, np.linalg.inv(T))   # extrinsic = world -> camera
    if not any(r['valid_depth_pixels'] for r in records):
        raise ValueError('RGB-D contains no valid depth samples for TSDF fusion')
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    removed_fragments = 0
    if s['min_component_triangles'] > 0 and len(mesh.triangles):
        labels, counts, _ = mesh.cluster_connected_triangles()
        labels, counts = np.asarray(labels), np.asarray(counts)
        small = counts[labels] < s['min_component_triangles']
        removed_fragments = int((counts < s['min_component_triangles']).sum())
        mesh.remove_triangles_by_mask(small)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise ValueError('TSDF fusion produced an empty mesh (check poses, depth_scale and depth range)')
    report = {
        'frames_total': len(frames), 'frames_integrated': len(chosen),
        'frame_indices': [r['frame_index'] for r in records], 'frames': records,
        'image_size': list(size), 'intrinsics': K.tolist(), 'depth_scale': scale,
        'settings': s, 'vertices': len(mesh.vertices), 'triangles': len(mesh.triangles),
        'removed_fragments': removed_fragments,
        'coordinate_frame': 'world, metres, Z up',
    }
    return mesh, report
