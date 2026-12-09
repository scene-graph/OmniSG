"""Geometry-only V1 global discovery cameras (no instance/label/model inputs).

Free-space labels are conservative geometric estimates, not certified occupancy
of open scans. Visibility is measured on an area-uniform surface sample.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np


def _scene(vertices, faces):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(vertices, np.float32)),
        o3d.core.Tensor(np.asarray(faces, np.uint32))))
    return scene


def _tensor(value):
    import open3d as o3d
    return o3d.core.Tensor(np.asarray(value, np.float32))


def mesh_geometry(vertices, faces):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError('QAGVS requires finite vertices and valid triangle indices')
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 1e-12
    if not valid.any():
        raise ValueError('QAGVS mesh contains no nondegenerate surface')
    return v, f[valid], cross[valid] / lengths[valid, None], lengths[valid] / 2


def sample_surface(vertices, faces, count=50000, seed=42):
    v, f, normals, areas = mesh_geometry(vertices, faces)
    raw_v, raw_f = np.asarray(vertices), np.asarray(faces)
    original_ids = np.flatnonzero(np.linalg.norm(np.cross(
        raw_v[raw_f[:, 1]] - raw_v[raw_f[:, 0]],
        raw_v[raw_f[:, 2]] - raw_v[raw_f[:, 0]]), axis=1) > 1e-12)
    if count < 1:
        raise ValueError('surface_samples must be positive')
    rng = np.random.default_rng(seed)
    triangle_ids = rng.choice(len(f), count, p=areas / areas.sum())
    uv = rng.random((count, 2)); uv = np.where((uv.sum(1) > 1)[:, None], 1 - uv, uv)
    tris = v[f[triangle_ids]]
    points = tris[:, 0] + uv[:, :1] * (tris[:, 1] - tris[:, 0]) + uv[:, 1:] * (tris[:, 2] - tris[:, 0])
    # Samples are uniform per unit area, so each carries equal surface area.
    return {'points': points, 'normals': normals[triangle_ids],
            'triangle_ids': original_ids[triangle_ids], 'area_weights': np.full(count, areas.sum() / count),
            'total_area_m2': float(areas.sum())}


def _positive(cfg, key, default):
    x = float(cfg.get(key, default))
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f'{key} must be positive and finite')
    return x


class GeometrySpace:
    def __init__(self, vertices, faces, cfg):
        import open3d as o3d
        self.cfg = cfg
        self.v, self.f, self.normals, self.areas = mesh_geometry(vertices, faces)
        self.up = {'x': 0, 'y': 1, 'z': 2}.get(cfg.get('up_axis', 'z'))
        if self.up is None:
            raise ValueError('up_axis must be x, y or z')
        if cfg.get('units', 'meters') != 'meters':
            raise ValueError('QAGVS requires metric geometry; convert coordinates explicitly')
        self.horizontal = [a for a in range(3) if a != self.up]
        self.lo, self.hi = self.v.min(0), self.v.max(0)
        self.scene = _scene(self.v, self.f)
        self.clearance = _positive(cfg, 'min_surface_clearance_m', .15)
        self.solids = []
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(self.v), o3d.utility.Vector3iVector(self.f))
        labels, counts, _ = mesh.cluster_connected_triangles(); labels = np.asarray(labels)
        volume = float(np.prod(self.hi - self.lo))
        # A closed room shell encloses free space. Only small watertight
        # components are classified as solid; larger shells remain ambiguous.
        for ident, count in enumerate(counts):
            if count < 4:
                continue
            part = o3d.geometry.TriangleMesh(mesh)
            part.remove_triangles_by_mask(labels != ident); part.remove_unreferenced_vertices()
            if (part.is_watertight()
                    and np.prod(part.get_axis_aligned_bounding_box().get_extent()) < .25 * volume):
                self.solids.append(_scene(np.asarray(part.vertices), np.asarray(part.triangles)))
        centroids = self.v[self.f].mean(1)
        horizontal = np.abs(self.normals[:, self.up]) >= .9
        low = centroids[:, self.up] <= self.lo[self.up] + .25 * (self.hi[self.up] - self.lo[self.up])
        # Lowest substantial horizontal height band, geometry only.
        bins = np.floor((centroids[:, self.up] - self.lo[self.up]) / .1).astype(int)
        floor_faces = None
        for band in sorted(set(bins[horizontal & low])):
            selected = horizontal & low & (bins == band)
            if self.areas[selected].sum() >= .5:
                # Include the adjacent band so the upper surface of a thin
                # floor slab is not mistaken for an obstacle above its base.
                floor_faces = self.f[horizontal & low & (bins >= band) & (bins <= band + 1)]; break
        self.floor = _scene(self.v, floor_faces) if floor_faces is not None else None

    def check(self, pos, floor_height=None):
        pos = np.asarray(pos, float)
        result = {'position': pos.tolist(), 'space_status': 'unknown', 'valid': False, 'reason': None}
        def fail(reason):
            result['reason'] = reason
            return result
        if np.any(pos < self.lo) or np.any(pos > self.hi):
            return fail('outside_scene_bounds')
        distance = float(self.scene.compute_distance(_tensor([pos])).numpy()[0])
        result['surface_clearance_m'] = distance
        if distance < self.clearance:
            result['space_status'] = 'collision'
            return fail('insufficient_clearance')
        for solid in self.solids:
            if solid.compute_occupancy(_tensor([pos]), nsamples=3).numpy()[0] > .5:
                result['space_status'] = 'solid'
                return fail('inside_closed_solid')
        if self.floor is None:
            return fail('unknown_no_reliable_floor')
        down = np.zeros(3); down[self.up] = -1
        ray = np.r_[pos, down][None]
        floor_d = float(self.floor.cast_rays(_tensor(ray))['t_hit'].numpy()[0])
        if not np.isfinite(floor_d):
            return fail('unknown_no_floor_support')
        local_floor = pos[self.up] - floor_d
        result['local_floor_height'] = local_floor
        full_d = float(self.scene.cast_rays(_tensor(ray))['t_hit'].numpy()[0])
        if not np.isfinite(full_d) or abs(full_d - floor_d) > .03:
            return fail('floor_path_blocked')
        if floor_height is not None and abs(local_floor - floor_height) > .03:
            return fail('inconsistent_floor_height')
        # Floor-backed point must be bounded on enough horizontal directions.
        # This rejects exterior apron geometry without trusting open-mesh SDF.
        directions = np.zeros((16, 3))
        angle = np.arange(16) * 2 * np.pi / 16
        directions[:, self.horizontal[0]] = np.cos(angle)
        directions[:, self.horizontal[1]] = np.sin(angle)
        rays = np.c_[np.repeat(pos[None], 16, axis=0), directions]
        hits = self.scene.cast_rays(_tensor(rays))['t_hit'].numpy()
        enclosure = float(np.isfinite(hits).mean())
        result['horizontal_enclosure_fraction'] = enclosure
        if enclosure < .75:
            return fail('unknown_insufficient_enclosure')
        result.update(valid=True, space_status='estimated_interior', reason=None)
        return result

    def positions(self):
        spacing = _positive(self.cfg, 'grid_spacing_m', .5)
        heights = [float(x) for x in self.cfg.get('camera_heights_m', [1.2, 1.6])]
        if not heights or any(not np.isfinite(x) or x <= 0 for x in heights):
            raise ValueError('camera_heights_m must contain positive finite heights')
        positions = []; records = []
        if self.floor is None:
            return [], [{'valid': False, 'space_status': 'unknown', 'reason': 'unknown_no_reliable_floor'}]
        a, b = self.horizontal
        for x in np.arange(self.lo[a] + spacing / 2, self.hi[a], spacing):
            for y in np.arange(self.lo[b] + spacing / 2, self.hi[b], spacing):
                origin = np.zeros(3); origin[a] = x; origin[b] = y; origin[self.up] = self.hi[self.up] + 1
                down = np.zeros(3); down[self.up] = -1
                t = float(self.floor.cast_rays(_tensor([np.r_[origin, down]]))['t_hit'].numpy()[0])
                if not np.isfinite(t):
                    records.append({'position': origin.tolist(), 'valid': False,
                                    'space_status': 'unknown', 'reason': 'unknown_no_floor_support'})
                    continue
                floor = origin[self.up] - t
                for height in heights:
                    pos = origin.copy(); pos[self.up] = floor + height
                    record = self.check(pos, floor); records.append(record)
                    if record['valid']:
                        positions.append(pos)
        return positions, records


def candidate_poses(positions, cfg, up_axis='z'):
    step = _positive(cfg, 'azimuth_step_deg', 45)
    if step > 360:
        raise ValueError('azimuth_step_deg cannot exceed 360')
    elevations = np.asarray(cfg.get('elevation_angles_deg', [-20, 0, 20]), float)
    if not len(elevations) or not np.isfinite(elevations).all() or (np.abs(elevations) >= 89).any():
        raise ValueError('candidate elevations must be finite and between -89 and 89')
    limit = int(cfg.get('max_candidates', 1000))
    if limit < 1:
        raise ValueError('max_candidates must be positive')
    up = {'x': 0, 'y': 1, 'z': 2}[up_axis]; horizontal = [i for i in range(3) if i != up]
    directions = []
    for az in np.arange(0, 360, step):
        for el in elevations:
            t, e = np.deg2rad([az, el]); d = np.zeros(3)
            d[horizontal] = [np.cos(t) * np.cos(e), np.sin(t) * np.cos(e)]; d[up] = np.sin(e)
            directions.append(d)
    total = len(positions) * len(directions)
    # Uniformly stride through position+direction combinations, deterministic.
    indices = np.linspace(0, total - 1, min(total, limit), dtype=int) if total else []
    poses = []
    for i in indices:
        pos = np.asarray(positions[i // len(directions)], float)
        poses.append({'name': f'global_{len(poses):04d}', 'pos': pos,
                      'target': pos + directions[i % len(directions)]})
    return poses


def camera_rays(pose, width, height, fov):
    import open3d as o3d
    from .pointcloud import _camera_axes
    _, _, up = _camera_axes(np.asarray(pose['pos']), np.asarray(pose['target']))
    return o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=float(fov), center=np.asarray(pose['target'], np.float32),
        eye=np.asarray(pose['pos'], np.float32), up=-np.asarray(up, np.float32),
        width_px=int(width), height_px=int(height))


def visible_surface(scene, samples, pose, width=768, height=768, fov=60, tolerance=.001):
    from .pointcloud import _camera_axes
    pos = np.asarray(pose['pos']); target = np.asarray(pose['target'])
    forward, right, up = _camera_axes(pos, target)
    delta = samples['points'] - pos
    z = delta @ forward; focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    x = width / 2 + focal * (delta @ right) / np.maximum(z, 1e-8)
    y = height / 2 - focal * (delta @ up) / np.maximum(z, 1e-8)
    distance = np.linalg.norm(delta, axis=1)
    # Two-sided normal fallback: scan winding is not guaranteed reliable.
    incidence = np.abs(np.sum(samples['normals'] * (-delta / np.maximum(distance[:, None], 1e-8)), axis=1))
    eligible = np.flatnonzero((z > .001) & (x >= 0) & (x < width) & (y >= 0) & (y < height) & (incidence >= .05))
    if not len(eligible):
        return np.empty(0, dtype=int)
    directions = delta[eligible] / distance[eligible, None]
    rays = np.c_[np.broadcast_to(pos, directions.shape), directions]
    hit = scene.cast_rays(_tensor(rays))['t_hit'].numpy()
    return eligible[np.isfinite(hit) & (np.abs(hit - distance[eligible]) <= tolerance)]


_POPCOUNT = np.array([int(x).bit_count() for x in range(256)], np.uint8)


def greedy_coverage(packed, sample_count, top_k=4):
    """Equal-area samples: exact set-cover marginal gains, no double counting."""
    if not len(packed):
        return [], [], 0.0
    covered = np.zeros(packed.shape[1], np.uint8); chosen = []; gains = []
    for _ in range(min(top_k, len(packed))):
        marginal = _POPCOUNT[np.bitwise_and(packed, np.bitwise_not(covered))].sum(1).astype(float)
        marginal[chosen] = -1
        index = int(np.argmax(marginal))
        if marginal[index] <= 0:
            break
        chosen.append(index); gains.append(float(marginal[index] / sample_count))
        covered |= packed[index]
    return chosen, gains, float(_POPCOUNT[covered].sum() / sample_count)


def surface_quality(samples, indices, pose, width=768, fov=60, cfg=None):
    """Perspective projected pixels per m², with incidence and saturation.

    Ray visibility is supplied by indices. For unreliable winding the default
    is two-sided incidence; oriented normals can be explicitly requested.
    """
    from .pointcloud import _camera_axes
    cfg = cfg or {}
    lower = float(cfg.get('min_pixels_per_square_meter', 1000))
    upper = float(cfg.get('target_pixels_per_square_meter', 10000))
    if not np.isfinite([lower, upper]).all() or lower < 0 or upper <= lower:
        raise ValueError('quality pixel density thresholds require 0 <= min < target')
    normal_mode = cfg.get('normal_mode', 'two_sided')
    if normal_mode not in ('two_sided', 'oriented'):
        raise ValueError('normal_mode must be two_sided or oriented')
    delta = samples['points'][indices] - np.asarray(pose['pos'])
    normals = samples['normals'][indices]
    distance = np.linalg.norm(delta, axis=1)
    forward, _, _ = _camera_axes(np.asarray(pose['pos']), np.asarray(pose['target']))
    cos_axis = np.maximum(delta @ forward / np.maximum(distance, 1e-8), 1e-8)
    cosine = np.sum(normals * (-delta / np.maximum(distance[:, None], 1e-8)), axis=1)
    incidence = np.clip(np.abs(cosine) if normal_mode == 'two_sided' else cosine, 0, 1)
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    # Perspective pixel density: dOmega/dArea=incidence/r²,
    # dPixels/dOmega=fx*fy/cos(optical_axis_angle)^3; fx=fy here.
    density = focal**2 * incidence / np.maximum(distance**2 * cos_axis**3, 1e-8)
    resolution = np.clip((density - lower) / (upper - lower), 0, 1)
    return {'quality': (resolution * incidence).astype(np.float32),
            'resolution': resolution, 'angle': incidence, 'pixels_per_square_meter': density}


def greedy_quality(rows, sample_count, top_k=4, weights=None):
    """Sparse (sample_indices, qualities) rows, weighted best-quality objective."""
    weights = np.ones(sample_count) if weights is None else np.asarray(weights, float)
    if (weights.shape != (sample_count,) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError('quality coverage needs finite nonnegative area weights')
    # Accumulate in float64: rounding a stored best value down must not create
    # a spurious positive gain for an otherwise identical repeated view.
    best = np.zeros(sample_count, np.float64); selected = []; gains = []
    for _ in range(min(top_k, len(rows))):
        marginal = np.array([np.sum(weights[idx] * np.maximum(q - best[idx], 0))
                             for idx, q in rows], float)
        marginal[selected] = -1
        index = int(np.argmax(marginal))
        if marginal[index] <= 0:
            break
        selected.append(index); gains.append(float(marginal[index] / weights.sum()))
        idx, q = rows[index]; best[idx] = np.maximum(best[idx], q)
    return selected, gains, float(np.dot(best, weights) / weights.sum())


def pose_record(pose):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in pose.items()}


def select_global_views(vertices, faces, cfg, width=768, height=768, fov=60, visibility_faces=None):
    started = time.monotonic()
    method = cfg.get('method', 'visibility_aware')
    if method not in ('visibility_aware', 'quality_aware'):
        raise ValueError('global view method must be visibility_aware or quality_aware')
    quality_aware = method == 'quality_aware'
    quality_cfg = cfg.get('quality') or {}
    if width < 1 or height < 1 or not 0 < fov < 179:
        raise ValueError('invalid rendering dimensions or FOV')
    top_k = int(cfg.get('top_k', 4))
    if top_k < 1:
        raise ValueError('top_k must be positive')
    space = GeometrySpace(vertices, faces, cfg)
    visibility_scene = space.scene if visibility_faces is None else _scene(vertices, visibility_faces)
    positions, position_records = space.positions()
    poses = candidate_poses(positions, cfg, cfg.get('up_axis', 'z'))
    samples = sample_surface(vertices, faces, int(cfg.get('surface_samples', 50000)), int(cfg.get('random_seed', 42)))
    count = len(samples['points']); packed = []; valid = []; records = []; quality_rows = []
    resolution = int(cfg.get('analysis_resolution', 160))
    if resolution < 16:
        raise ValueError('analysis_resolution must be at least 16')
    analysis_height = max(1, round(resolution * height / width))
    tolerance = max(.001, float(np.linalg.norm(space.hi - space.lo)) * 1e-5)
    for pose in poses:
        record = pose_record(pose)
        depths = visibility_scene.cast_rays(camera_rays(pose, resolution, analysis_height, fov))['t_hit'].numpy()
        pixel_fraction = float(np.isfinite(depths).mean())
        record['valid_pixel_fraction'] = pixel_fraction
        indices = visible_surface(visibility_scene, samples, pose, width, height, fov, tolerance)
        record['surface_coverage'] = len(indices) / count
        # Non-safety quality gates may be relaxed if they alone prevent top-k.
        record['valid'] = bool(len(indices) and pixel_fraction >= .1)
        record['rejection_reason'] = None if record['valid'] else ('empty_surface_visibility' if not len(indices) else 'low_valid_pixel_fraction')
        record['relaxed'] = False
        records.append(record)
        if len(indices):
            mask = np.zeros(count, bool); mask[indices] = True
            packed.append(np.packbits(mask)); valid.append((pose, record))
            if quality_aware:
                components = surface_quality(samples, indices, pose, width, fov, quality_cfg)
                q = components['quality']
                quality_rows.append((indices.astype(np.int32), q))
                record.update(quality_weighted_coverage=float(q.sum() / count),
                              mean_resolution_quality=float(components['resolution'].mean()),
                              mean_angle_quality=float(components['angle'].mean()))
    matrix = np.asarray(packed, np.uint8) if packed else np.empty((0, math.ceil(count / 8)), np.uint8)
    primary = [i for i, (_, row) in enumerate(valid) if row['valid']]
    def choose(pool):
        if quality_aware:
            return greedy_quality([quality_rows[i] for i in pool], count, top_k, samples['area_weights'])
        return greedy_coverage(matrix[pool], count, top_k)
    chosen, gains, objective = choose(primary)
    chosen = [primary[i] for i in chosen]
    if len(chosen) < top_k:
        # Only relax the pixel-fraction gate. Collision/unknown-space positions
        # are absent from the candidate pool and can never be reintroduced.
        expanded, expanded_gains, expanded_objective = choose(list(range(len(valid))))
        if len(expanded) > len(chosen):
            chosen, gains, objective = expanded, expanded_gains, expanded_objective
            for index in chosen:
                row = valid[index][1]
                if not row['valid']:
                    row.update(valid=True, relaxed=True, rejection_reason=None)
    selected = []
    for rank, (index, gain) in enumerate(zip(chosen, gains)):
        pose, record = valid[index]
        record.update(selected_rank=rank, marginal_gain=gain)
        selected.append(pose)
    covered = np.bitwise_or.reduce(matrix[chosen], axis=0) if chosen else np.zeros(math.ceil(count / 8), np.uint8)
    coverage = float(_POPCOUNT[covered].sum() / count)
    report = {'method': method, 'up_axis': cfg.get('up_axis', 'z'),
        'position_count': len(position_records),
        'valid_position_count': len(positions), 'candidate_count': len(poses),
        'valid_view_count': sum(r['valid'] for r in records), 'selected_count': len(selected),
        'surface_samples': count, 'surface_area_m2': samples['total_area_m2'],
        'surface_coverage': coverage, 'marginal_gains': gains,
        'objective': 'quality_weighted_coverage' if quality_aware else 'surface_coverage',
        'objective_value': objective,
        'quality_weighted_coverage': objective if quality_aware else None,
        'quality_configuration': quality_cfg if quality_aware else None,
        'selection_seconds': time.monotonic() - started,
        'status': 'complete' if len(selected) == top_k else 'insufficient_valid_views',
        'free_space_note': 'estimated interior: local floor, unobstructed floor path, clearance and horizontal enclosure; open scans have no certified room-interior guarantee; unknown rejected',
        'normal_policy': quality_cfg.get('normal_mode', 'two_sided') if quality_aware else 'two_sided',
        'positions': position_records, 'candidates': records,
        'selected': [dict(pose_record(valid[i][0]), marginal_gain=g) for i, g in zip(chosen, gains)]}
    return selected, report, samples


def write_debug(directory, report, samples):
    from PIL import Image, ImageDraw
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    files = {'candidates.json': report['candidates'],
             'rejected_views.json': [r for r in report['candidates'] if not r['valid']],
             'camera_positions.json': report['positions'], 'selected_views.json': report['selected'],
             'coverage_summary.json': {k: v for k, v in report.items() if k not in ('positions', 'candidates', 'selected')}}
    for name, data in files.items():
        (directory / name).write_text(json.dumps(data, indent=2), encoding='utf-8')
    np.savez_compressed(directory / 'surface_samples.npz', **samples)
    rows = [r for r in report['positions'] if 'position' in r]
    selected_positions = {tuple(r['pos']) for r in report['selected']}
    lines = ['ply', 'format ascii 1.0', f'element vertex {len(rows)}',
             'property float x', 'property float y', 'property float z',
             'property uchar red', 'property uchar green', 'property uchar blue', 'end_header']
    for r in rows:
        color = ((30, 70, 240) if tuple(r['position']) in selected_positions
                 else (40, 160, 70) if r['valid'] else (200, 70, 70))
        lines.append(' '.join(map(str, r['position'] + list(color))))
    (directory / 'camera_positions.ply').write_text('\n'.join(lines) + '\n')
    if rows:
        horizontal = [i for i in range(3) if i != {'x': 0, 'y': 1, 'z': 2}[report['up_axis']]]
        positions = np.array([r['position'] for r in rows])[:, horizontal]
        lo, hi = positions.min(0), positions.max(0)
        canvas = Image.new('RGB', (800, 800), 'white'); draw = ImageDraw.Draw(canvas)
        def project(p):
            x, y = 30 + (np.asarray(p)[horizontal] - lo) / np.maximum(hi - lo, .01) * 740
            return float(x), float(800-y)
        for r in rows:
            x, y = project(r['position']); color = 'green' if r['valid'] else 'red'
            draw.ellipse((x-2,y-2,x+2,y+2), fill=color)
        for i, r in enumerate(report['selected']):
            x,y = project(r['pos']); draw.ellipse((x-7,y-7,x+7,y+7), outline='blue', width=3)
            draw.text((x+8,y),str(i),fill='blue')
        canvas.save(directory / 'camera_positions_top.png')
